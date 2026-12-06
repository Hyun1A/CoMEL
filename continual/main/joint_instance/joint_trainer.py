"""Upper bounds: all five organs merged and trained at once.

``weak``  = GDAT + BPPL with slide labels only.
``full``  = GDAT with the ground-truth instance labels supervising the attention.
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataloader import C16Dataset, C16Dataset_Joint, collate_bag
from main.continual_instance.cdatmil_ppl_ft_trainer import CDATMIL_PPL_FT_Trainer
from utils import normalize_attn, seed_torch


class JointTrainer(CDATMIL_PPL_FT_Trainer):

    def build_model(self):
        self.args.n_classes = 2 * len(self.tasks)
        super().build_model()

    def before_task(self, task_idx):
        self.current_task = task_idx
        self.labels = list(range(2 * len(self.tasks)))
        sets = []
        for t_idx, t in enumerate(self.tasks):
            labels = [int(l) + 2 * t_idx for l in t['train_l']]
            sets.append(C16Dataset(t['train_p'], labels, root=t['root'], is_train=True,
                                   max_patch=self.args.max_patch))
        self.train_loader = DataLoader(C16Dataset_Joint(sets), batch_size=1, shuffle=True,
                                       num_workers=self.args.num_workers,
                                       collate_fn=collate_bag,
                                       persistent_workers=self.args.num_workers > 0,
                                       prefetch_factor=2 if self.args.num_workers > 0 else None)
        self.set_optimizer()
        self.bag_acc_running = 0.0

    def train_epoch(self, epoch):
        """Labels already carry their organ offset, so skip the +2*current_task shift."""
        import time
        self.model.train()
        n_correct, n_seen, loss_sum = 0, 0, 0.0
        t0 = time.time()
        for i, (features, label, patch_labels, coords, name) in enumerate(self.train_loader):
            features = features.to(self.device, non_blocking=True).float()
            # coords stay on CPU: only the region packing uses them
            y = torch.tensor([label], device=self.device)
            self.patch_labels = patch_labels.reshape(-1).to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            loss, correct = self.observe(features, y, coords, epoch)
            loss_sum += float(loss)
            n_correct += int(correct)
            n_seen += 1
            if (i + 1) % self.args.log_iter == 0 and not self.args.no_log:
                print(f'  [joint ep {epoch} {i+1}/{len(self.train_loader)}] '
                      f'loss {loss_sum/(i+1):.4f} acc {n_correct/n_seen:.3f} '
                      f'({(time.time()-t0)/(i+1)*1000:.0f} ms/it)', flush=True)
        if self.scheduler is not None:
            self.scheduler.step()
        self.bag_acc_running = n_correct / max(n_seen, 1)
        return loss_sum / max(n_seen, 1), self.bag_acc_running, time.time() - t0

    def compute_loss(self, features, y, coords, epoch):
        if self.args.joint_supervision == 'weak':
            return super().compute_loss(features, y, coords, epoch)

        logits, attn, bag_feat, inst_feat, aux = self.forward_bag(features, coords)
        logits = logits.view(1, -1)
        loss = self.criterion(logits, y)
        correct = bool((logits.detach().argmax(dim=1) == y).item())

        alpha = normalize_attn(attn.float()).clamp(1e-10, 1.)
        probs = torch.stack([1. - alpha, alpha], dim=1).clamp(min=1e-10)
        log_probs = torch.log(probs / probs.sum(dim=1, keepdim=True))
        loss = loss + self.args.lambda1 * F.nll_loss(log_probs, self.patch_labels)
        return loss, correct

    def cl_train(self):
        seed_torch(self.args.seed + self.fold)
        self.before_task(0)
        for epoch in range(self.args.num_epoch):
            loss, acc, dt = self.train_epoch(epoch)
            print(f'[fold {self.fold}][joint] epoch {epoch+1}/{self.args.num_epoch} '
                  f'loss {loss:.4f} train_bag_acc {acc:.3f} {dt:.0f}s', flush=True)
        self.current_task = len(self.tasks) - 1
        self.evaluate_all(self.current_task)
        self.save_results()
