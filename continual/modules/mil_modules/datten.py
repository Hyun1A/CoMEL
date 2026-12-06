import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Gate-free ABMIL attention head (Ilse et al., 2018)."""

    def __init__(self, input_dim=512, act='tanh', bias=False, dropout=False):
        super().__init__()
        self.L, self.D, self.K = input_dim, 256, 1

        layers = [nn.Linear(self.L, self.D, bias=bias)]
        if act == 'gelu':
            layers += [nn.GELU()]
        elif act == 'relu':
            layers += [nn.ReLU()]
        elif act == 'tanh':
            layers += [nn.Tanh()]
        if dropout:
            layers += [nn.Dropout(0.25)]
        layers += [nn.Linear(self.D, self.K, bias=bias)]
        self.attention = nn.Sequential(*layers)

    def forward(self, x, no_norm=False):
        # The attention logits are a single scalar per instance and drive both
        # localisation and the BPPL prototypes; in bf16 they quantise hard
        # enough that thousands of instances collide, so this head is always
        # evaluated in fp32.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            A = self.attention(x)
            A = torch.transpose(A, -1, -2)  # K x N
            A_ori = A.clone()
            A = F.softmax(A, dim=-1)
            out = torch.matmul(A, x)
        return (out, A_ori) if no_norm else (out, A)


class DAttention(nn.Module):
    def __init__(self, input_dim=512, act='tanh', bias=False, dropout=False):
        super().__init__()
        self.attention = Attention(input_dim, act, bias, dropout)

    def forward(self, x, return_attn=False, no_norm=False, **kwargs):
        x, attn = self.attention(x, no_norm)
        if return_attn:
            return x.squeeze(1), attn.squeeze(1)
        return x.squeeze(1)
