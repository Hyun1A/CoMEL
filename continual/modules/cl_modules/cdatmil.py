"""Grouped Double Attention Transformer (GDAT), Sec. 3.2 of the paper.

Instances are laid out on a square pseudo-grid and averaged inside FxF windows
to give ``m = M / F^2`` group tokens ``X_A``.  Standard attention is then
replaced by

    O = Attn(Q, K_A, Attn(Q_A, K, V)) + eta * V,

which costs O(mM) instead of O(M^2) while still mixing information globally.
The residual ``eta * V`` restores the per-instance diversity that the grouped
attention washes out.
"""
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..mil_modules.datten import DAttention


def initialize_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                m.bias.data.zero_()
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)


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
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class GDATAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.,
                 window=16, eta=0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window = window
        self.eta = eta

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj_drop = nn.Dropout(proj_drop)

    def _grid(self, n):
        side = int(np.ceil(np.sqrt(n)))
        side = side + (-side % self.window)
        return side

    def _group_tokens(self, x, side, n):
        """Mean-pool each FxF window of the pseudo-grid, ignoring padding."""
        b, _, c = x.shape
        f = self.window
        pad = side * side - n
        if pad > 0:
            x = torch.cat([x, x.new_zeros(b, pad, c)], dim=1)
        mask = x.new_ones(1, side * side, 1)
        if pad > 0:
            mask[:, n:] = 0.

        g = side // f
        xg = x.view(b, g, f, g, f, c).permute(0, 1, 3, 2, 4, 5).reshape(b, g * g, f * f, c)
        mg = mask.view(1, g, f, g, f, 1).permute(0, 1, 3, 2, 4, 5).reshape(1, g * g, f * f, 1)
        x_a = (xg * mg).sum(dim=2) / mg.sum(dim=2).clamp(min=1.)
        return x, x_a

    def forward(self, x):
        b, n, c = x.shape
        side = self._grid(n)
        x_pad, x_a = self._group_tokens(x, side, n)
        n_pad = x_pad.shape[1]
        m = x_a.shape[1]

        qkv = self.qkv(x_pad).reshape(b, n_pad, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)                      # b, h, n_pad, hd
        qkv_a = self.qkv(x_a).reshape(b, m, 3, self.num_heads, self.head_dim)
        q_a, k_a = qkv_a.permute(2, 0, 3, 1, 4)[:2]               # b, h, m, hd

        # Attn(Q_A, K, V): group tokens gather from every instance
        group_v = F.scaled_dot_product_attention(q_a, k, v)       # b, h, m, hd
        # Attn(Q, K_A, .): every instance reads back from the group tokens
        out = F.scaled_dot_product_attention(q, k_a, group_v)     # b, h, n_pad, hd

        out = out + self.eta * v
        out = out.transpose(1, 2).reshape(b, n_pad, c)[:, :n]
        return self.proj_drop(self.proj(out))


class GDATBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0.,
                 attn_drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm,
                 window=16, eta=0.1):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = GDATAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                  attn_drop=attn_drop, proj_drop=drop,
                                  window=window, eta=eta)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class CDATMIL(nn.Module):
    """GDAT re-embedding + ABMIL aggregation + per-task linear heads."""

    def __init__(self, input_dim=1024, mlp_dim=512, act='relu', n_classes=2, dropout=0.25,
                 n_layers=2, n_heads=8, mlp_ratio=4., trans_dropout=0.1, qkv_bias=False,
                 da_act='tanh', window=16, eta=0.1):
        super().__init__()
        self.mlp_dim = mlp_dim

        emb = [nn.Linear(input_dim, mlp_dim)]
        emb += [nn.ReLU()] if act.lower() == 'relu' else [nn.GELU()]
        self.patch_to_emb = nn.Sequential(*emb)
        self.dp = nn.Dropout(dropout) if dropout > 0. else nn.Identity()

        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.agent_blocks = nn.ModuleList([
            GDATBlock(dim=mlp_dim, num_heads=n_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                      drop=trans_dropout, attn_drop=0., norm_layer=norm_layer,
                      act_layer=nn.GELU, window=window, eta=eta)
            for _ in range(n_layers)])

        self.pool_fn = DAttention(mlp_dim, da_act, bias=False, dropout=False)
        self.classifier = nn.ModuleList([nn.Linear(mlp_dim, n_classes)])

        self.apply(initialize_weights)

    # ------------------------------------------------------------------ api
    def add_head(self, n_classes, freeze_old=True):
        device = self.classifier[-1].weight.device
        if freeze_old:
            for p in self.classifier[-1].parameters():
                p.requires_grad_(False)
        head = nn.Linear(self.mlp_dim, n_classes).to(device)
        nn.init.xavier_normal_(head.weight)
        head.bias.data.zero_()
        self.classifier.append(head)

    def forward(self, x, return_attn=False, no_norm=False, return_inst=False):
        x = self.dp(self.patch_to_emb(x))
        for block in self.agent_blocks:
            x = block(x)
        x_inst = x
        x_bag, attn = self.pool_fn(x, return_attn=True, no_norm=no_norm)

        logits = torch.cat([head(x_bag) for head in self.classifier], dim=-1)

        out = (logits,)
        if return_attn:
            out = out + (attn,)
        if return_inst:
            out = out + (x_bag, x_inst)
        return out[0] if len(out) == 1 else out
