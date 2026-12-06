"""ConSlide: HIT backbone + Breakup-Reorganize (BuRo) rehearsal.

Follows ``models/conslide.py`` of the official release: the slide loss is
``CE + 1e-5 * sim_loss``; at every step one previous task is drawn at random and
two pseudo-WSIs (one per class of that task) are reorganised from the region
buffer and added with weight ``alpha``.
"""
import numpy as np
import torch

from cl_utils.buffer import RegionBuffer
from main.continual_instance.base_trainer import BaseTrainer
from modules.mil_modules.hit import pack_regions, unpack_scores


class ConSlide_Trainer(BaseTrainer):

    uses_regions = True

    def __init__(self, args, fold, tasks):
        args.model = 'hit'
        super().__init__(args, fold, tasks)
        # buffer_size counts WSI equivalents. A WSI averages ~16k patches and a
        # region holds ~patches_per_region/2 of them, so this stores the same
        # amount of *content* as an ER buffer of the same nominal size.
        self.region_width = args.patches_per_region
        regions_per_wsi = max(16000 // max(self.region_width // 2, 1), 1)
        self.buffer = RegionBuffer(args.buffer_size * regions_per_wsi, self.device,
                                   sample_ratio=0.2, region_width=self.region_width)
        self.alpha = 0.2
        self.replay_min, self.replay_max = 100, 250

    def observe(self, features, y, coords, epoch):
        packed, index = pack_regions(features, coords,
                                     target_occupancy=self.args.patches_per_region // 2)
        with self.amp_ctx():
            logits, sim_loss = self.model(packed, return_attn=False)
            logits = logits.view(1, -1)
            loss = self.criterion(logits, y) + 1e-5 * sim_loss
            pred = logits.detach().argmax(dim=1)
            correct = bool((pred == y).item())

            if not self.buffer.is_empty() and self.current_task > 0:
                t = int(np.random.randint(self.current_task))
                size = int(np.random.randint(self.replay_min, self.replay_max))
                for cls in (2 * t, 2 * t + 1):
                    pseudo = self.buffer.get_pseudo_wsi(cls, size)
                    if pseudo is None:
                        continue
                    buf_logits, buf_sim = self.model(pseudo, return_attn=False)
                    buf_y = torch.tensor([cls], device=self.device)
                    loss = loss + self.alpha * self.criterion(buf_logits.view(1, -1), buf_y)

        self.backward_step(loss)
        return loss.detach(), correct

    @torch.no_grad()
    def after_task(self, task_idx):
        """BuRo: break every WSI of the finished task up and store 20% of its regions."""
        n = 0
        for features, label, patch_labels, coords, name in self.train_loader:
            features = features.to(self.device).float()
            coords = coords.to(self.device)
            packed, _ = pack_regions(features, coords,
                                     target_occupancy=self.args.patches_per_region // 2)
            self.buffer.add_data(packed[0], packed[1],
                                 int(label) + 2 * task_idx, task_idx)
            n += 1
        print(f'[BuRo] stored regions from {n} slides of task {task_idx}; '
              f'buffer holds {len(self.buffer)} regions', flush=True)
