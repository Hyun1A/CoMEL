"""GDAT (+BPPL) trained sequentially without any CL mechanism -> lower bound."""
import torch
import torch.nn.functional as F

from main.continual_instance.base_trainer import BaseTrainer
from utils import normalize_attn


class CDATMIL_PPL_FT_Trainer(BaseTrainer):

    # --------------------------------------------------------------- losses
    def bppl_loss(self, attn, bag_feat, inst_feat, correct, is_positive_bag):
        """Bag Prototypes-based Pseudo-Labeling, Eqs. (5)-(9)."""
        a = self.args
        attn, inst_feat = attn.float(), inst_feat.float()
        zero = attn.sum() * 0.
        if not a.use_ppl or not is_positive_bag:
            return zero, zero
        # 1(Y_hat = Y): a wrongly classified bag contributes no pseudo-label
        if not correct:
            return zero, self._l_sep_only(attn, inst_feat)

        alpha = normalize_attn(attn, detach_max=bool(a.detach_max))    # (M,)
        attn_norm = attn / attn.sum().clamp(min=1e-10)
        rev = (1. - alpha)
        rev = rev / rev.sum().clamp(min=1e-10)

        x_bag = attn_norm @ inst_feat                                  # (D,)
        x_bag_rev = rev @ inst_feat                                    # (D,)

        l_sep = F.cosine_similarity(x_bag, x_bag_rev, dim=0)

        x_mean = (x_bag + x_bag_rev) / 2.
        r_pos = x_bag - x_mean
        r_neg = x_bag_rev - x_mean
        resid = inst_feat - x_mean
        sim_neg = F.cosine_similarity(resid, r_neg.unsqueeze(0), dim=1)
        sim_pos = F.cosine_similarity(resid, r_pos.unsqueeze(0), dim=1)
        p = torch.softmax(torch.stack([sim_neg, sim_pos], dim=1) / a.ppl_T, dim=1)
        p_hat, y_hat = p.max(dim=1)                                    # class 1 == tumor

        tau1 = 0.5 + a.ppl_tau * self.bag_acc_running
        keep = p_hat > tau1
        self._update_pl_stats(keep, y_hat)
        if keep.sum() == 0:
            return zero, l_sep

        probs = torch.stack([1. - alpha, alpha], dim=1).clamp(min=1e-10, max=1.)
        log_probs = torch.log(probs / probs.sum(dim=1, keepdim=True))
        l_m = F.nll_loss(log_probs[keep], y_hat[keep], reduction='sum') / alpha.numel()
        return l_m, l_sep

    @torch.no_grad()
    def _update_pl_stats(self, keep, y_hat):
        """Score pseudo-labels against the held-out patch labels (never used for training)."""
        s = getattr(self, 'pl_stats', None)
        t = self.cur_patch_labels
        if s is None or t is None or t.numel() != keep.numel():
            return
        k, yh, t = keep.cpu(), y_hat.cpu(), (t == 1)
        s['bags'] += 1
        s['inst'] += int(k.numel())
        s['true_pos'] += int(t.sum())
        s['kept'] += int(k.sum())
        s['kept_pos'] += int((k & (yh == 1)).sum())
        s['kept_pos_true'] += int((k & (yh == 1) & t).sum())
        s['kept_neg'] += int((k & (yh == 0)).sum())
        s['kept_neg_true'] += int((k & (yh == 0) & ~t).sum())

    def _l_sep_only(self, attn, inst_feat):
        attn, inst_feat = attn.float(), inst_feat.float()
        alpha = normalize_attn(attn, detach_max=bool(self.args.detach_max))
        attn_norm = attn / attn.sum().clamp(min=1e-10)
        rev = (1. - alpha)
        rev = rev / rev.sum().clamp(min=1e-10)
        return F.cosine_similarity(attn_norm @ inst_feat, rev @ inst_feat, dim=0)

    def compute_loss(self, features, y, coords, epoch):
        logits, attn, bag_feat, inst_feat, aux = self.forward_bag(features, coords)
        logits = logits.view(1, -1)
        loss = self.criterion(logits, y)
        pred = logits.detach().argmax(dim=1)
        correct = bool((pred == y).item())

        warmup = self.args.warmup_epoch if self.current_task == 0 else \
            max(self.args.warmup_epoch, self.args.warmup_epoch_cl)
        if self.args.use_ppl and epoch >= warmup:
            is_pos = bool((y % 2 == 1).item())
            if is_pos:
                l_m, l_sep = self.bppl_loss(attn, bag_feat.view(-1), inst_feat, correct, is_pos)
                loss = loss + self.args.lambda1 * l_m + self.args.lambda2 * l_sep
        if aux is not None:
            loss = loss + 1e-5 * aux
        return loss, correct

    # --------------------------------------------------------------- observe
    def observe(self, features, y, coords, epoch):
        with self.amp_ctx():
            loss, correct = self.compute_loss(features, y, coords, epoch)
        self.backward_step(loss)
        return loss.detach(), correct
