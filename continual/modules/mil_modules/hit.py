"""Hierarchical Interaction Transformer (HIT) of ConSlide, ICCV 2023.

Re-implemented on top of flat 256x256 UNI patch features: the HIPT region
embeddings used by the authors are not available here, so a region token is the
mean of the patch tokens falling inside the same spatial window and the
``ConvPool`` region summariser becomes a masked mean + projection (regions are
sparse here, so a fixed 8x8 convolution does not apply).  Everything else
follows ``backbone/hit.py`` of the official release: per-region inner
self-attention, a detached inner -> outer update, outer self-attention over
region tokens plus a CLS token, the region-similarity consistency loss, and
attention rollout as the region importance used for localisation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_rollout_attention(all_layer_matrices, start_layer=0):
    num_tokens = all_layer_matrices[0].shape[1]
    batch_size = all_layer_matrices[0].shape[0]
    eye = torch.eye(num_tokens, device=all_layer_matrices[0].device)
    eye = eye.expand(batch_size, num_tokens, num_tokens)
    mats = [m + eye for m in all_layer_matrices]
    mats = [m / m.sum(dim=-1, keepdim=True) for m in mats]
    joint = mats[start_layer]
    for i in range(start_layer + 1, len(mats)):
        joint = mats[i].bmm(joint)
    return joint


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Attention(nn.Module):
    def __init__(self, dim, hidden_dim, num_heads=2, qkv_bias=False,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qk = nn.Linear(dim, hidden_dim * 2, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, key_mask=None):
        B, N, C = x.shape
        qk = self.qk(x).reshape(B, N, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = qk[0], qk[1]
        v = self.v(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        if key_mask is not None:  # key_mask: (B, N) with True = valid
            attn = attn.masked_fill(~key_mask[:, None, None, :], float('-inf'))
        attn = attn.softmax(dim=-1)
        attn = torch.nan_to_num(attn)
        attn = self.attn_drop(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        return self.proj_drop(self.proj(out)), attn


class RegionPool(nn.Module):
    """Masked-mean replacement for ConSlide's ConvPool."""

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, tokens, mask):
        w = mask.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.)
        return self.fc(self.norm(pooled))


class HITBlock(nn.Module):
    def __init__(self, outer_dim, inner_dim, outer_num_heads=2, inner_num_heads=2,
                 mlp_ratio=2., qkv_bias=False, drop=0., attn_drop=0.,
                 norm_layer=nn.LayerNorm):
        super().__init__()
        self.inner_norm1 = norm_layer(inner_dim)
        self.inner_attn = Attention(inner_dim, inner_dim, inner_num_heads, qkv_bias,
                                    attn_drop, drop)
        self.inner_norm2 = norm_layer(inner_dim)
        self.inner_mlp = Mlp(inner_dim, int(inner_dim * mlp_ratio), drop=drop)

        self.outer_norm1 = norm_layer(outer_dim)
        self.outer_attn = Attention(outer_dim, outer_dim, outer_num_heads, qkv_bias,
                                    attn_drop, drop)
        self.outer_norm2 = norm_layer(outer_dim)
        self.outer_mlp = Mlp(outer_dim, int(outer_dim * mlp_ratio), drop=drop)

        self.region_pool = RegionPool(inner_dim, outer_dim)

    def forward(self, inner_tokens, outer_tokens, mask, sim_mat):
        res, inner_attn = self.inner_attn(self.inner_norm1(inner_tokens), key_mask=mask)
        inner_tokens = inner_tokens + res
        inner_tokens = inner_tokens + self.inner_mlp(self.inner_norm2(inner_tokens))

        pooled = self.region_pool(inner_tokens, mask)                   # (R, outer_dim)
        std = pooled.std()
        pooled_std = (pooled - pooled.mean()) / (std + 1e-6)
        sim_inner = pooled_std @ pooled_std.t()
        sim_loss = (sim_inner - sim_mat).pow(2).mean()

        outer_tokens = torch.cat(
            [outer_tokens[:, :1], (outer_tokens[:, 1:] + pooled.detach().unsqueeze(0)) / 2],
            dim=1)

        res, outer_attn = self.outer_attn(self.outer_norm1(outer_tokens))
        outer_tokens = outer_tokens + res
        outer_tokens = outer_tokens + self.outer_mlp(self.outer_norm2(outer_tokens))
        return inner_tokens, outer_tokens, inner_attn, outer_attn, sim_loss


class HITMIL(nn.Module):
    def __init__(self, input_dim=1024, inner_dim=384, outer_dim=384, depth=2,
                 inner_heads=2, outer_heads=2, mlp_ratio=2., n_classes=2, drop=0.):
        super().__init__()
        self.outer_dim = outer_dim
        self.fc1 = nn.Sequential(nn.Linear(input_dim, inner_dim), nn.ReLU())
        self.fc2 = nn.Sequential(nn.Linear(input_dim, outer_dim), nn.ReLU())
        self.cls_token = nn.Parameter(torch.zeros(1, 1, outer_dim))
        nn.init.trunc_normal_(self.cls_token, std=.02)

        self.blocks = nn.ModuleList([
            HITBlock(outer_dim, inner_dim, outer_heads, inner_heads, mlp_ratio, drop=drop)
            for _ in range(depth)])
        self.norm = nn.LayerNorm(outer_dim)
        self.classifier = nn.ModuleList([nn.Linear(outer_dim, n_classes)])

    def add_head(self, n_classes, freeze_old=True):
        device = self.classifier[-1].weight.device
        if freeze_old:
            for p in self.classifier[-1].parameters():
                p.requires_grad_(False)
        self.classifier.append(nn.Linear(self.outer_dim, n_classes).to(device))

    def forward(self, packed, return_attn=False):
        """``packed`` is (tokens (R, P, D), mask (R, P)) produced by ``pack_regions``."""
        tokens, mask = packed
        w = mask.unsqueeze(-1).to(tokens.dtype)
        region_feat = (tokens * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.)

        inner_tokens = self.fc1(tokens)
        outer = self.fc2(region_feat)
        std = outer.std()
        outer_std = (outer - outer.mean()) / (std + 1e-6)
        sim_mat = outer_std @ outer_std.t()

        outer_tokens = torch.cat([self.cls_token, outer.unsqueeze(0)], dim=1)

        sim_loss = 0.
        attn_maps, last_inner_attn = [], None
        for blk in self.blocks:
            inner_tokens, outer_tokens, inner_attn, outer_attn, loss = \
                blk(inner_tokens, outer_tokens, mask, sim_mat)
            attn_maps.append(outer_attn.mean(dim=1))
            last_inner_attn = inner_attn
            sim_loss = sim_loss + loss

        rollout = compute_rollout_attention(attn_maps)
        region_attn = rollout[0, 0, 1:]                                  # (R,)

        slide_feat = self.norm(outer_tokens)[:, 0]
        logits = torch.cat([head(slide_feat) for head in self.classifier], dim=-1)

        if not return_attn:
            return logits, sim_loss

        # hierarchical readout: region importance x attention received inside the region
        inner_sal = last_inner_attn.mean(dim=1).mean(dim=1)              # (R, P)
        inner_sal = inner_sal * mask.to(inner_sal.dtype)
        inner_sal = inner_sal / inner_sal.sum(dim=1, keepdim=True).clamp(min=1e-8)
        patch_score = region_attn.unsqueeze(1) * inner_sal               # (R, P)
        return logits, sim_loss, patch_score, region_attn


# --------------------------------------------------------------------- packing
def estimate_region_px(coords, target_occupancy=32, max_regions=4096):
    """Pick a square window so that an occupied window holds ~`target_occupancy` patches."""
    diffs = []
    for axis in (0, 1):
        u = torch.unique(coords[:, axis])
        if u.numel() > 1:
            d = torch.diff(u)
            d = d[d > 0]
            if d.numel():
                diffs.append(int(torch.mode(d).values.item()))
    step = max(1, min(diffs) if diffs else 1)

    rpx = step
    for _ in range(16):
        g = coords // rpx
        n_reg = torch.unique(g[:, 0] * 1_000_003 + g[:, 1]).numel()
        if coords.shape[0] / max(n_reg, 1) >= target_occupancy and n_reg <= max_regions:
            break
        rpx *= 2
    return rpx


def pack_regions(features, coords, max_patch_per_region=64, target_occupancy=32):
    """Group patches into spatial regions and return padded tokens + mask + index map.

    The inner attention costs O(R * P^2) with P the padded region width, so a
    single crowded region would otherwise set P for the whole slide. Regions
    holding more than ``max_patch_per_region`` patches are therefore split into
    several chunks; no patch is dropped.
    """
    # The index arithmetic needs several `.item()` reads; doing it on the CPU
    # keeps them off the critical path (on GPU each one is a full sync).
    coords = coords.cpu()
    rpx = estimate_region_px(coords, target_occupancy)
    key = (coords // rpx)
    key = key[:, 0] * 1_000_003 + key[:, 1]
    _, region_id = torch.unique(key, return_inverse=True)
    n_keys = int(region_id.max().item()) + 1

    order = torch.argsort(region_id, stable=True)
    sorted_rid = region_id[order]
    counts = torch.bincount(sorted_rid, minlength=n_keys)
    offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    pos_within = torch.arange(sorted_rid.numel()) - offsets[sorted_rid]

    chunk = pos_within // max_patch_per_region
    pos = pos_within % max_patch_per_region
    comb = sorted_rid * (int(chunk.max().item()) + 1) + chunk
    _, sorted_rid = torch.unique(comb, return_inverse=True)
    n_regions = int(sorted_rid.max().item()) + 1
    P = int(pos.max().item()) + 1

    dev = features.device
    order, sorted_rid, pos = order.to(dev), sorted_rid.to(dev), pos.to(dev)
    tokens = features.new_zeros(n_regions, P, features.shape[1])
    mask = torch.zeros(n_regions, P, dtype=torch.bool, device=features.device)
    tokens[sorted_rid, pos] = features[order]
    mask[sorted_rid, pos] = True
    return (tokens, mask), (sorted_rid, pos, order, n_regions, P)


def unpack_scores(patch_score, index, n_patch):
    """Scatter per-(region, slot) scores back to the original patch order."""
    sorted_rid, pos, order, _, _ = index
    out = patch_score.new_zeros(n_patch)
    out[order] = patch_score[sorted_rid, pos]
    return out
