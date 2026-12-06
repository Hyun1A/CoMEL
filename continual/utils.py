import random

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)


def seed_torch(seed=2021):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def optimal_thresh(fpr, tpr, thresholds, p=0):
    loss = (fpr - tpr) - p * tpr / (fpr + tpr + 1)
    idx = np.argmin(loss, axis=0)
    return fpr[idx], tpr[idx], thresholds[idx]


def normalize_attn(attn, eps=1e-10, detach_max=False):
    """alpha_m = (a_m - min_i a_i) / max_i a_i, cf. Sec. 3.3 of the paper.

    ``detach_max`` stops the gradient through the denominator. Without it the
    pseudo-label loss can raise alpha on its positive set simply by shrinking
    max(a), i.e. by flattening the attention until every instance ties at the
    maximum, which makes the pseudo-label set grow without bound.
    """
    a_min = attn.min(dim=0, keepdim=True)[0]
    a_max = attn.max(dim=0, keepdim=True)[0]
    if detach_max:
        a_max = a_max.detach()
    return (attn - a_min) / (a_max + eps)


def bag_scores(bag_labels, bag_probs, n_classes):
    """Bag-level accuracy / AUC / macro-P / macro-R / macro-F1."""
    bag_labels = np.asarray(bag_labels)
    bag_probs = np.asarray(bag_probs)
    onehot = np.eye(n_classes)[bag_labels]
    try:
        auc_value = roc_auc_score(onehot, bag_probs, multi_class="ovr", average="macro")
    except ValueError:
        auc_value = float("nan")
    preds = bag_probs.argmax(axis=1)
    pred_onehot = np.eye(n_classes)[preds]
    precision, recall, fscore, _ = precision_recall_fscore_support(
        onehot, pred_onehot, average="macro", zero_division=0)
    accuracy = accuracy_score(bag_labels, preds)
    return accuracy, auc_value, precision, recall, fscore, preds


def instance_scores(bag_labels, slide_patch_labels, slide_patch_probs, th_patch=None):
    """Instance-level metrics for one task.

    ``slide_patch_labels`` / ``slide_patch_probs`` are per-slide 1-D arrays of
    binary tumor labels and tumor probabilities.  ``th_patch`` is the operating
    point; when ``None`` it is picked on this set with Youden's J and returned so
    later evaluations of the same task reuse it (the model must not be re-tuned
    on a task it has already left).
    """
    labels_cat = np.concatenate(slide_patch_labels)
    probs_cat = np.concatenate(slide_patch_probs)

    fpr, tpr, thresholds = roc_curve(labels_cat, probs_cat, pos_label=1)
    if th_patch is None:
        th_patch = float(optimal_thresh(fpr, tpr, thresholds)[2])
        if not np.isfinite(th_patch):   # sklearn puts +inf first; keep it usable
            th_patch = float(probs_cat.max())
    try:
        auc_patch = roc_auc_score(labels_cat, probs_cat)
    except ValueError:
        auc_patch = float("nan")

    preds_cat = (probs_cat >= th_patch).astype(np.int64)
    acc_patch = accuracy_score(labels_cat, preds_cat)
    _, _, fscore_patch, _ = precision_recall_fscore_support(
        labels_cat, preds_cat, average="binary", zero_division=0)

    ious, dices, n_tumor = [], [], 0
    for bag_label, plabel, pprob in zip(bag_labels, slide_patch_labels, slide_patch_probs):
        if bag_label % 2 == 0:  # tumor slides only; classes are offset by 2 * task
            continue
        n_tumor += 1
        true_area = float((plabel == 1).sum())
        pred = (pprob >= th_patch).astype(np.int64)
        pred_area = float((pred == 1).sum())
        overlap = float(((plabel == 1) & (pred == 1)).sum())
        ious.append(overlap / (true_area + pred_area - overlap + 1e-5))
        dices.append(2 * overlap / (true_area + pred_area + 1e-5))

    miou = float(np.mean(ious)) if ious else float("nan")
    dice = float(np.mean(dices)) if dices else float("nan")
    return acc_patch, auc_patch, fscore_patch, miou, dice, th_patch, n_tumor


def final_average(matrix):
    """A_N = mean_l R[N-1][l] over all tasks."""
    last = matrix[-1]
    return float(np.mean([v for v in last if v is not None]))


def forgetting(matrix):
    """F = 1/(N-1) sum_l max_{n<=N-1} R[n][l] - R[N-1][l]  (Eq. S3)."""
    n_tasks = len(matrix)
    if n_tasks < 2:
        return float("nan")
    vals = []
    for l in range(n_tasks - 1):
        prev = [matrix[n][l] for n in range(l, n_tasks - 1) if matrix[n][l] is not None]
        if not prev:
            continue
        vals.append(max(prev) - matrix[n_tasks - 1][l])
    return float(np.mean(vals)) if vals else float("nan")
