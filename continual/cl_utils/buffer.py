"""Rehearsal buffers.

``Buffer`` is the classic reservoir buffer used by ER: it stores whole bags, so
its size is expressed in WSIs.  ``RegionBuffer`` implements the
Breakup-Reorganize (BuRo) rehearsal of ConSlide: a WSI is broken into regions,
a random 20% of them enter the buffer, and a replayed sample is a pseudo-WSI
reorganised out of randomly drawn regions of the same class.
"""
import numpy as np
import torch


def reservoir(num_seen_examples: int, buffer_size: int) -> int:
    if num_seen_examples < buffer_size:
        return num_seen_examples
    rand = np.random.randint(0, num_seen_examples + 1)
    return rand if rand < buffer_size else -1


class Buffer:
    """Reservoir buffer of whole bags; payload is kept on CPU in fp16."""

    def __init__(self, buffer_size, device):
        self.buffer_size = int(buffer_size)
        self.device = device
        self.num_seen_examples = 0
        self.examples = [None] * self.buffer_size
        self.labels = [None] * self.buffer_size

    def __len__(self):
        return min(self.num_seen_examples, self.buffer_size)

    def is_empty(self):
        return len(self) == 0

    def add_data(self, features, label):
        idx = reservoir(self.num_seen_examples, self.buffer_size)
        self.num_seen_examples += 1
        if idx < 0:
            return
        self.examples[idx] = features.detach().to("cpu", torch.float16).clone()
        self.labels[idx] = int(label)

    def get_data(self, n=1):
        size = len(self)
        choice = np.random.choice(size, size=min(n, size), replace=False)
        return [(self.examples[i].to(self.device, torch.float32), self.labels[i]) for i in choice]


class RegionBuffer:
    """BuRo buffer: regions are stored per (task, label) so they can be remixed."""

    def __init__(self, buffer_size, device, sample_ratio=0.2, region_width=64):
        self.buffer_size = int(buffer_size)          # in regions
        self.device = device
        self.sample_ratio = sample_ratio
        self.region_width = region_width
        self.regions = None                          # (buffer_size, P, D) fp16, CPU
        self.masks = None
        self.labels = []
        self.tasks = []
        self.by_label = {}
        self.num_seen = 0
        self.filled = 0

    def __len__(self):
        return self.filled

    def is_empty(self):
        return self.filled == 0

    def _alloc(self, P, D):
        self.regions = torch.zeros(self.buffer_size, P, D, dtype=torch.float16)
        self.masks = torch.zeros(self.buffer_size, P, dtype=torch.bool)
        self.labels = [-1] * self.buffer_size
        self.tasks = [-1] * self.buffer_size

    def add_data(self, tokens, mask, label, task):
        """Break a WSI up and keep a random ``sample_ratio`` of its regions."""
        n_reg, P, D = tokens.shape
        if self.regions is None:
            self._alloc(self.region_width, D)
        P = min(P, self.region_width)

        n_keep = max(1, int(np.ceil(self.sample_ratio * n_reg)))
        sel = np.random.choice(n_reg, size=n_keep, replace=False)
        tok = tokens[sel, :P].detach().to("cpu", torch.float16)
        msk = mask[sel, :P].detach().cpu()
        for j in range(len(sel)):
            idx = reservoir(self.num_seen, self.buffer_size)
            self.num_seen += 1
            if idx < 0:
                continue
            old = self.labels[idx]
            if old >= 0:
                self.by_label[old].discard(idx)
            self.regions[idx, :P] = tok[j]
            self.masks[idx, :P] = msk[j]
            self.labels[idx] = int(label)
            self.tasks[idx] = int(task)
            self.by_label.setdefault(int(label), set()).add(idx)
            self.filled = max(self.filled, min(self.num_seen, self.buffer_size))

    def available_tasks(self):
        return sorted({t for t in self.tasks if t >= 0})

    def get_pseudo_wsi(self, label, n_regions):
        """Reorganise ``n_regions`` stored regions of class ``label`` into one bag."""
        idxs = self.by_label.get(label)
        if not idxs:
            return None
        idxs = np.fromiter(idxs, dtype=np.int64)
        sel = np.random.choice(idxs, size=min(n_regions, idxs.size),
                               replace=idxs.size < n_regions)
        sel = torch.from_numpy(sel)
        tokens = self.regions[sel].to(self.device, torch.float32, non_blocking=True)
        mask = self.masks[sel].to(self.device, non_blocking=True)
        return tokens, mask
