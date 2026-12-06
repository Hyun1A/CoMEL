"""Why OWLoRA keeps old organs: adapter overlap and interference on old-organ activations.

For a finished 5-task run (checkpoint ``<title>_task4.pt``):
  * overlap_U / overlap_V: ||Q_i^T Q_j||_F^2 / min(r_i, r_j) between the column spaces of
    adapters i < j (1 = same subspace, 0 = orthogonal), averaged over layers;
  * interference[l]: for the test slides of organ l, the norm of the output that the adapters
    learned *after* organ l add to each adapted layer, relative to the layer's output from the
    weights that existed when organ l was learned; averaged over slides and layers.

usage: python tools/subspace.py --titles comel_f0,comel_noproj_f0 --out subspace.json
"""
import argparse
import json
import os
import random
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, '..', 'continual'))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dataloader import C16Dataset, get_kflod, get_patient_label  # noqa: E402
from modules.cl_modules.cdatmil import CDATMIL  # noqa: E402
from modules.cl_modules.lora import OWLoRALinear, convert_linear_to_owlora  # noqa: E402
from utils import seed_torch  # noqa: E402


def build(sd, n_heads):
    model = CDATMIL(input_dim=1024, mlp_dim=512, n_classes=2, n_layers=2, n_heads=8,
                    da_act='tanh', window=16, eta=0.1)
    layers = convert_linear_to_owlora(model, min_out_features=1)
    for name, layer in layers.items():
        k = 0
        while f'{name}.U.{k}' in sd:
            layer.U.append(nn.Parameter(sd[f'{name}.U.{k}'].clone()))
            layer.V.append(nn.Parameter(sd[f'{name}.V.{k}'].clone()))
            layer.S.append(nn.Parameter(sd[f'{name}.S.{k}'].clone()))
            k += 1
        layer.basis_U = sd[f'{name}.basis_U'].clone()
        layer.basis_V = sd[f'{name}.basis_V'].clone()
    for _ in range(n_heads - 1):
        model.add_head(2)
    model.load_state_dict(sd, strict=True)
    return model, layers


def orth(m):
    q, _ = torch.linalg.qr(m.float())
    return q


def overlaps(layers):
    """Mean squared cosine of the principal angles (and the largest cosine) between adapters i < j."""
    st = {k: [] for k in ('U', 'V', 'Umax', 'Vmax')}
    for layer in layers.values():
        n = len(layer.U)
        for i in range(n):
            for j in range(i + 1, n):
                for key, A, B in (('U', layer.U[i], layer.U[j]), ('V', layer.V[i], layer.V[j])):
                    if min(A.shape[1], B.shape[1]) < 2 or A.shape[0] < 4:
                        continue
                    qa, qb = orth(A.detach()), orth(B.detach())
                    cos = torch.linalg.svdvals(qa.t() @ qb).clamp(max=1.0)
                    st[key].append(float(cos.pow(2).mean()))
                    st[key + 'max'].append(float(cos.max()))
    return {k: float(np.mean(v)) if v else float('nan') for k, v in st.items()}


class Probe:
    """Replaces OWLoRALinear.forward to measure what later adapters add for organ ``l``."""

    def __init__(self, layers):
        self.layers = layers
        self.l = 0
        self.acc = {name: [] for name in layers}
        for name, layer in layers.items():
            layer.forward = self._make(name, layer)

    def _make(self, name, layer):
        def fwd(x):
            base = F.linear(x, layer.weight, layer.bias)
            parts = [((x @ V) * S) @ U.t() for U, V, S in zip(layer.U, layer.V, layer.S)]
            old = base + sum(parts[:self.l]) if self.l > 0 else base
            later = sum(parts[self.l:]) if len(parts) > self.l else torch.zeros_like(base)
            self.acc[name].append(float(later.float().norm() / old.float().norm().clamp(min=1e-8)))
            return base + sum(parts) if parts else base
        return fwd


def tasks_for(fold, root, organs, seed=2021):
    seed_torch(seed)
    out = []
    for organ in organs:
        r = os.path.join(root, organ)
        p, l = get_patient_label(os.path.join(r, 'label.csv'))
        idx = np.arange(len(p))
        random.shuffle(idx)
        p, l = p[idx], l[idx]
        _, _, te_p, te_l, _, _ = get_kflod(3, p, l, 0.)
        out.append((r, te_p[fold], te_l[fold]))
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--titles', required=True)
    ap.add_argument('--ckpt_dir', default=os.path.join(_HERE, '..', 'output_v2'))
    ap.add_argument('--root', default='./data/comel_cache')
    ap.add_argument('--organs', default='mixed,HCC,prostate,HBP,colon')
    ap.add_argument('--max_slides', type=int, default=40)
    ap.add_argument('--task', type=int, default=-1, help='checkpoint index (default: last organ)')
    ap.add_argument('--out', default='subspace.json')
    args = ap.parse_args()
    organs = args.organs.split(',')
    dev = torch.device('cuda')
    res = {}
    for title in args.titles.split(','):
        task = args.task if args.task >= 0 else len(organs) - 1
        sd = torch.load(os.path.join(args.ckpt_dir, f'{title}_task{task}.pt'), map_location='cpu')
        model, layers = build(sd, task + 1)
        model.to(dev).eval()
        ov_ = overlaps(layers)
        fold = int(title.rsplit('_f', 1)[1])
        probe = Probe(layers)
        inter = []
        for l, (root, te_p, te_l) in enumerate(tasks_for(fold, args.root, organs[:task + 1])[:-1]):
            probe.l = l
            for name in probe.acc:
                probe.acc[name] = []
            ds = C16Dataset(te_p[:args.max_slides], te_l[:args.max_slides], root=root)
            for i in range(len(ds)):
                feats = ds[i][0].to(dev).float().unsqueeze(0)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    model(feats, return_attn=True)
            per_layer = {n: float(np.mean(v)) for n, v in probe.acc.items() if v}
            inter.append(dict(organ=organs[l], mean=float(np.mean(list(per_layer.values()))),
                              per_layer=per_layer))
        res[title] = dict(task=task, overlap=ov_, interference=inter)
        print(title, f'task {task} overlap U {ov_["U"]:.4f} (max cos {ov_["Umax"]:.3f}) V {ov_["V"]:.4f} (max cos {ov_["Vmax"]:.3f})',
              ' '.join(f"{d['organ']}:{d['mean']:.4f}" for d in inter), flush=True)
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
