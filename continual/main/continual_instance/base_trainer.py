import json
import os
import time
from collections import OrderedDict
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cl_utils.buffer import Buffer, RegionBuffer           # noqa: F401  (used by subclasses)
from dataloader import C16Dataset, collate_bag
from modules.cl_modules.cdatmil import CDATMIL
from modules.mil_modules.hit import HITMIL, pack_regions, unpack_scores
from utils import (final_average, forgetting, instance_scores, bag_scores,
                   normalize_attn, seed_torch)


class BaseTrainer:
    """Shared continual-MIL engine: task loop, optimisation, evaluation, logging."""

    uses_regions = False

    def __init__(self, args, fold, tasks):
        self.args = args
        self.fold = fold
        self.tasks = tasks                       # list of dicts with train/test splits
        self.n_tasks = len(tasks)
        self.current_task = 0
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.backends.cuda.matmul.allow_tf32 = args.precision != 'fp32'
        torch.backends.cudnn.allow_tf32 = args.precision != 'fp32'
        amp_dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16}.get(args.precision)
        self.amp_ctx = (lambda: torch.autocast('cuda', dtype=amp_dtype)) \
            if amp_dtype is not None else nullcontext
        self.scaler = torch.cuda.amp.GradScaler() if args.precision == 'fp16' else None
        self.criterion = nn.CrossEntropyLoss()

        self.th_patch = [None] * self.n_tasks    # frozen operating point per task
        self.R = {k: [[None] * self.n_tasks for _ in range(self.n_tasks)]
                  for k in ('acc_inst', 'iou', 'dice', 'acc_bag', 'auc_inst', 'f1_inst',
                            'acc_bag_masked')}
        self.history = []
        self.test_loaders = {}
        self.bag_logits = {}                     # "n_l" -> per-slide logits of all heads
        self.bag_targets = {}
        self.head_ref = []                       # own-task training logit stats per head
        self.pl_history = []                     # pseudo-label quality per epoch
        self.cur_patch_labels = None
        self.build_model()

    # ------------------------------------------------------------------ setup
    def build_model(self):
        a = self.args
        if a.model == 'hit':
            self.model = HITMIL(input_dim=a.input_dim, n_classes=a.n_classes).to(self.device)
            self.uses_regions = True
        else:
            self.model = CDATMIL(
                input_dim=a.input_dim, mlp_dim=a.mlp_dim, act=a.act, n_classes=a.n_classes,
                dropout=a.dropout, n_layers=a.n_trans_layers, n_heads=a.n_heads,
                mlp_ratio=a.mlp_ratio, trans_dropout=a.trans_drop_out, qkv_bias=a.qkv_bias,
                da_act=a.da_act, window=a.window, eta=a.eta).to(self.device)

    def make_loader(self, split, task_idx, shuffle):
        t = self.tasks[task_idx]
        ds = C16Dataset(t[f'{split}_p'], t[f'{split}_l'], root=t['root'],
                        is_train=shuffle, max_patch=self.args.max_patch if shuffle else 0)
        return DataLoader(ds, batch_size=1, shuffle=shuffle,
                          num_workers=self.args.num_workers, collate_fn=collate_bag,
                          persistent_workers=self.args.num_workers > 0,
                          prefetch_factor=2 if self.args.num_workers > 0 else None)

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def set_optimizer(self):
        a = self.args
        params = self.trainable_parameters()
        opt_cls = torch.optim.AdamW if a.opt == 'adamw' else torch.optim.Adam
        self.optimizer = opt_cls(params, lr=a.lr, weight_decay=a.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, a.num_epoch, 0) if a.lr_sche == 'cosine' else None

    # ------------------------------------------------------------- task hooks
    def before_task(self, task_idx):
        self.current_task = task_idx
        self.labels = [2 * task_idx, 2 * task_idx + 1]
        if task_idx > 0:
            self.model.add_head(self.args.n_classes, freeze_old=bool(self.args.freeze_old_heads))
        self.train_loader = self.make_loader('train', task_idx, shuffle=True)
        self.set_optimizer()
        self.bag_acc_running = 0.0               # E[1(Y_hat = Y)] used by BPPL's tau_1

    def after_task(self, task_idx):
        pass

    # ----------------------------------------------------------------- model
    def forward_bag(self, features, coords=None, return_attn=True):
        """Returns (logits, attn/patch_score, bag_feat, inst_feat, aux_loss)."""
        if self.uses_regions:
            packed, index = pack_regions(features, coords,
                                         target_occupancy=self.args.patches_per_region // 2)
            logits, sim_loss, patch_score, _ = self.model(packed, return_attn=True)
            score = unpack_scores(patch_score, index, features.shape[0])
            return logits, score, None, None, sim_loss
        logits, attn, bag_feat, inst_feat = self.model(
            features.unsqueeze(0), return_attn=True, no_norm=False, return_inst=True)
        return logits, attn.reshape(-1), bag_feat, inst_feat.squeeze(0), None

    # ----------------------------------------------------------------- train
    def observe(self, features, label, coords):
        raise NotImplementedError

    def backward_step(self, loss):
        """Backward + (optional) gradient surgery + optimiser step."""
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
        else:
            loss.backward()
        self.post_backward()
        if self.args.clip_grad > 0:
            torch.nn.utils.clip_grad_norm_(self.trainable_parameters(), self.args.clip_grad)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

    def post_backward(self):
        pass

    def reset_pl_stats(self):
        self.pl_stats = dict(bags=0, kept=0, kept_pos=0, kept_pos_true=0, kept_neg=0,
                             kept_neg_true=0, true_pos=0, inst=0)

    def log_pl_stats(self, epoch):
        s = getattr(self, 'pl_stats', None)
        if not s or s['bags'] == 0:
            return
        rec = dict(task=self.current_task, epoch=epoch, **s)
        rec['prec_pos'] = s['kept_pos_true'] / max(s['kept_pos'], 1)
        rec['prec_neg'] = s['kept_neg_true'] / max(s['kept_neg'], 1)
        rec['prec'] = (s['kept_pos_true'] + s['kept_neg_true']) / max(s['kept'], 1)
        rec['coverage'] = s['kept'] / max(s['inst'], 1)
        rec['pos_rate'] = s['kept_pos'] / max(s['inst'], 1)
        rec['true_pos_rate'] = s['true_pos'] / max(s['inst'], 1)
        self.pl_history.append(rec)

    def train_epoch(self, epoch):
        self.model.train()
        self.reset_pl_stats()
        n_correct, n_seen, loss_sum = 0, 0, 0.0
        t0 = time.time()
        for i, (features, label, patch_labels, coords, name) in enumerate(self.train_loader):
            features = features.to(self.device, non_blocking=True).float()
            # coords stay on CPU: only the region packing uses them
            y = torch.tensor([label + 2 * self.current_task], device=self.device)
            self.cur_patch_labels = patch_labels.reshape(-1)

            self.optimizer.zero_grad(set_to_none=True)
            loss, correct = self.observe(features, y, coords, epoch)
            loss_sum += float(loss)
            n_correct += int(correct)
            n_seen += 1

            if (i + 1) % self.args.log_iter == 0 and not self.args.no_log:
                print(f'  [task {self.current_task} ep {epoch} {i+1}/{len(self.train_loader)}] '
                      f'loss {loss_sum/(i+1):.4f} acc {n_correct/n_seen:.3f} '
                      f'({(time.time()-t0)/(i+1)*1000:.0f} ms/it)', flush=True)

        if self.scheduler is not None:
            self.scheduler.step()
        self.bag_acc_running = n_correct / max(n_seen, 1)
        self.log_pl_stats(epoch)
        return loss_sum / max(n_seen, 1), self.bag_acc_running, time.time() - t0

    def train_task(self, task_idx):
        for epoch in range(self.args.num_epoch):
            loss, acc, dt = self.train_epoch(epoch)
            if not self.args.no_log:
                print(f'[fold {self.fold}][task {task_idx}] epoch {epoch+1}/{self.args.num_epoch} '
                      f'loss {loss:.4f} train_bag_acc {acc:.3f} {dt:.0f}s', flush=True)
            if self.args.eval_interval and (epoch + 1) % self.args.eval_interval == 0 \
                    and epoch + 1 < self.args.num_epoch:
                self.evaluate_all(task_idx, tag=f'ep{epoch+1}')

    # ------------------------------------------------------------------ eval
    @torch.no_grad()
    def evaluate_task(self, task_idx, n_classes):
        self.model.eval()
        if task_idx not in self.test_loaders:
            self.test_loaders[task_idx] = self.make_loader('test', task_idx, shuffle=False)
        loader = self.test_loaders[task_idx]
        bag_labels, bag_probs, p_labels, p_probs, raw_logits = [], [], [], [], []
        for features, label, patch_labels, coords, name in loader:
            features = features.to(self.device, non_blocking=True).float()
            # coords stay on CPU: only the region packing uses them
            with self.amp_ctx():
                logits, score, _, _, _ = self.forward_bag(features, coords)
            logits = logits.float()
            raw_logits.append(logits.reshape(-1).cpu().numpy())
            prob = torch.softmax(logits, dim=-1).reshape(-1).cpu().numpy()
            if prob.shape[0] < n_classes:
                prob = np.pad(prob, (0, n_classes - prob.shape[0]))
            bag_probs.append(prob[:n_classes])
            bag_labels.append(label + 2 * task_idx)
            p_probs.append(normalize_attn(score.float()).cpu().numpy())
            p_labels.append(patch_labels.reshape(-1).numpy())

        acc_bag, auc_bag, _, _, _, _ = bag_scores(bag_labels, bag_probs, n_classes)
        # M.ACC_bag (paper Sec. S2, following ConSlide): argmax restricted to the task's classes
        own = np.stack([p[2 * task_idx:2 * task_idx + 2] for p in bag_probs])
        acc_bag_masked = float(np.mean(own.argmax(axis=1) == np.asarray(bag_labels) - 2 * task_idx))
        acc_i, auc_i, f1_i, miou, dice, th, n_tumor = instance_scores(
            bag_labels, p_labels, p_probs, th_patch=self.th_patch[task_idx])
        if self.th_patch[task_idx] is None:
            self.th_patch[task_idx] = th
        self._last_logits = (raw_logits, bag_labels)
        return dict(acc_bag=acc_bag, auc_bag=auc_bag, acc_inst=acc_i, auc_inst=auc_i,
                    f1_inst=f1_i, iou=miou, dice=dice, th=th, n_tumor=n_tumor,
                    acc_bag_masked=acc_bag_masked)

    @torch.no_grad()
    def collect_head_ref(self, task_idx):
        """Logit statistics of every head on the finished task's own training slides.

        Only scalars per head are kept (no slides), so post-hoc calibration of
        per-task heads stays memory-free.
        """
        self.model.eval()
        loader = self.make_loader('train', task_idx, shuffle=False)
        rows = []
        for features, label, patch_labels, coords, name in loader:
            features = features.to(self.device, non_blocking=True).float()
            with self.amp_ctx():
                logits, _, _, _, _ = self.forward_bag(features, coords)
            rows.append(logits.float().reshape(-1).cpu().numpy())
        L = np.stack(rows)
        self.head_ref.append(dict(task=task_idx, mean=L.mean(0).tolist(), std=L.std(0).tolist(),
                                  n=int(L.shape[0])))

    def evaluate_all(self, task_idx, tag='final'):
        n_classes = 2 * (task_idx + 1)
        row = {}
        for l in range(task_idx + 1):
            m = self.evaluate_task(l, n_classes)
            row[self.tasks[l]['organ']] = m
            if tag == 'final':
                for k in self.R:
                    self.R[k][task_idx][l] = m[k]
                lg, tg = self._last_logits
                self.bag_logits[f'{task_idx}_{l}'] = [[round(float(v), 4) for v in x] for x in lg]
                self.bag_targets[f'{task_idx}_{l}'] = [int(v) for v in tg]
            print(f'[fold {self.fold}][after task {task_idx}][{tag}] eval on '
                  f'{self.tasks[l]["organ"]}: ACCbag {m["acc_bag"]*100:.2f} '
                  f'ACCinst {m["acc_inst"]*100:.2f} IoU {m["iou"]*100:.2f} '
                  f'Dice {m["dice"]*100:.2f} (th {m["th"]:.3f})', flush=True)
        avg = {k: float(np.mean([v[k] for v in row.values()]))
               for k in ('acc_bag', 'acc_inst', 'iou', 'dice')}
        print(f'[fold {self.fold}][after task {task_idx}][{tag}] AVG '
              f'ACCbag {avg["acc_bag"]*100:.2f} ACCinst {avg["acc_inst"]*100:.2f} '
              f'IoU {avg["iou"]*100:.2f} Dice {avg["dice"]*100:.2f}', flush=True)
        self.history.append({'task': task_idx, 'tag': tag, 'per_task': row, 'avg': avg})

    # ------------------------------------------------------------------ main
    def cl_train(self):
        seed_torch(self.args.seed + self.fold)
        for t in range(self.n_tasks):
            self.before_task(t)
            self.train_task(t)
            self.after_task(t)
            self.collect_head_ref(t)
            self.evaluate_all(t)
            self.save_results()
            self.save_checkpoint(t)
        self.save_results()

    def save_checkpoint(self, task_idx):
        if not getattr(self.args, 'save_ckpt', 1):
            return
        os.makedirs(self.args.output_path, exist_ok=True)
        path = os.path.join(self.args.output_path, f'{self.args.title}_task{task_idx}.pt')
        torch.save(self.model.state_dict(), path)

    def summary(self):
        """Metrics over the largest prefix of tasks that has been fully evaluated."""
        done = -1
        for n in range(self.n_tasks):
            if all(self.R['acc_inst'][n][l] is not None for l in range(n + 1)):
                done = n
        if done < 0:
            return {}
        out = {'n_tasks_done': done + 1}
        for k, mat in self.R.items():
            sub = [row[:done + 1] for row in mat[:done + 1]]
            out[k] = final_average(sub)
        out['forget_inst'] = forgetting([r[:done + 1] for r in self.R['acc_inst'][:done + 1]])
        out['forget_bag'] = forgetting([r[:done + 1] for r in self.R['acc_bag'][:done + 1]])
        return out

    def save_results(self):
        os.makedirs(self.args.output_path, exist_ok=True)
        path = os.path.join(self.args.output_path,
                            f'{self.args.title}.json')
        payload = {
            'args': vars(self.args),
            'fold': self.fold,
            'organs': [t['organ'] for t in self.tasks],
            'R': self.R,
            'history': self.history,
            'summary': self.summary(),
            'bag_logits': self.bag_logits,
            'bag_targets': self.bag_targets,
            'head_ref': self.head_ref,
            'pl_history': self.pl_history,
        }
        with open(path, 'w') as f:
            json.dump(payload, f, indent=2)
