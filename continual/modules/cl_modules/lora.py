"""Orthogonal Weighted Low-Rank Adaptation (OWLoRA), Sec. 3.4 of the paper.

A linear weight after the n-th task is represented as

    W_n = sum_{k<=n} U_k S_k V_k^T,

where ``U_k`` / ``V_k`` have orthonormal columns and ``S_k`` is diagonal.  MIL
models have to be trained from scratch, so the first task trains the dense
weight and is afterwards compressed by SVD to the principal subspace that keeps
a fraction ``eps`` of the squared singular-value mass; that subspace becomes the
first frozen basis.  Later tasks train one low-rank adapter each under

  * intra-orthogonality: ``||U^T U - I||_F^2 + ||V^T V - I||_F^2`` (Eq. 10), and
  * inter-orthogonality: gradients are projected onto the complement of the span
    of all previously learned bases (Eq. 11).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _orthonormal_complement(basis, out_dim, rank, device, dtype, generator=None):
    """Random orthonormal ``out_dim x rank`` matrix orthogonal to ``basis``."""
    g = torch.randn(out_dim, rank, device=device, dtype=dtype, generator=generator)
    if basis is not None and basis.shape[1] > 0:
        g = g - basis @ (basis.t() @ g)
    q, _ = torch.linalg.qr(g)
    return q[:, :rank].contiguous()


class OWLoRALinear(nn.Linear):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__(in_features, out_features, bias=bias)
        self.U = nn.ParameterList()
        self.V = nn.ParameterList()
        self.S = nn.ParameterList()
        self.register_buffer("basis_U", torch.zeros(out_features, 0))
        self.register_buffer("basis_V", torch.zeros(in_features, 0))
        self.forms = []

    # ------------------------------------------------------------------ fwd
    def forward(self, x):
        out = F.linear(x, self.weight, self.bias)
        for U, V, S in zip(self.U, self.V, self.S):
            out = out + ((x @ V) * S) @ U.t()
        return out

    # -------------------------------------------------------------- bases
    def _append_basis(self, U_new, V_new):
        bu = torch.cat([self.basis_U, U_new.detach()], dim=1)
        bv = torch.cat([self.basis_V, V_new.detach()], dim=1)
        # re-orthonormalise so the projector stays exact
        self.basis_U = torch.linalg.qr(bu)[0].contiguous()
        self.basis_V = torch.linalg.qr(bv)[0].contiguous()

    @torch.no_grad()
    def fold_initial_basis(self, eps=0.99, append_basis=False):
        """Compress the densely trained first-task weight (Fig. 4, left).

        ``append_basis`` adds the retained principal directions to the
        projection basis.  It is off by default: for eps=0.99 the retained rank
        is ~0.95 * min(in, out), which would leave no free subspace for the
        later tasks (the reference implementation has the same behaviour).
        """
        W = self.weight.data
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)
        energy = torch.cumsum(S ** 2, dim=0) / (S ** 2).sum()
        d = int(torch.searchsorted(energy, torch.tensor(eps, device=energy.device)).item()) + 1
        d = max(1, min(d, S.numel()))
        U_t, S_t, Vh_t = U[:, :d], S[:d], Vh[:d]
        self.weight.data = (U_t * S_t) @ Vh_t
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        if append_basis:
            self._append_basis(U_t, Vh_t.t())
        return d

    @torch.no_grad()
    def freeze_last_adapter(self):
        if len(self.U) == 0:
            return
        U, V, S = self.U[-1], self.V[-1], self.S[-1]
        U.requires_grad_(False)
        V.requires_grad_(False)
        S.requires_grad_(False)
        self._append_basis(U.data, V.data)

    @torch.no_grad()
    def add_adapter(self, rank, form='svd'):
        """``svd``: U S V^T with orthonormal U, V in the free subspace and S = 0.
        ``ba``: plain LoRA B A (B = 0, A random), S fixed to 1, no orthogonality."""
        dev, dt = self.weight.device, self.weight.dtype
        free_u = self.out_features - self.basis_U.shape[1]
        free_v = self.in_features - self.basis_V.shape[1]
        if form == 'ba':
            rank = min(rank, self.out_features, self.in_features)
            A = torch.empty(self.in_features, rank, device=dev, dtype=dt)
            nn.init.kaiming_uniform_(A.t(), a=5 ** 0.5)
            self.U.append(nn.Parameter(torch.zeros(self.out_features, rank, device=dev, dtype=dt)))
            self.V.append(nn.Parameter(A))
            self.S.append(nn.Parameter(torch.ones(rank, device=dev, dtype=dt), requires_grad=False))
            self.forms.append('ba')
            return
        rank = min(rank, self.out_features, self.in_features, max(free_u, 1), max(free_v, 1))
        if rank <= 0:
            return
        U = _orthonormal_complement(self.basis_U, self.out_features, rank, dev, dt)
        V = _orthonormal_complement(self.basis_V, self.in_features, rank, dev, dt)
        self.U.append(nn.Parameter(U))
        self.V.append(nn.Parameter(V))
        self.S.append(nn.Parameter(torch.zeros(rank, device=dev, dtype=dt)))
        self.forms.append('svd')

    # --------------------------------------------------------------- losses
    def intra_ortho_loss(self):
        if len(self.U) == 0:
            return None
        U, V = self.U[-1], self.V[-1]
        eye_u = torch.eye(U.shape[1], device=U.device, dtype=U.dtype)
        eye_v = torch.eye(V.shape[1], device=V.device, dtype=V.dtype)
        return ((U.t() @ U - eye_u) ** 2).sum() + ((V.t() @ V - eye_v) ** 2).sum()

    @torch.no_grad()
    def project_grads(self):
        if len(self.U) == 0:
            return
        U, V = self.U[-1], self.V[-1]
        if U.grad is not None and self.basis_U.shape[1] > 0:
            U.grad -= self.basis_U @ (self.basis_U.t() @ U.grad)
        if V.grad is not None and self.basis_V.shape[1] > 0:
            V.grad -= self.basis_V @ (self.basis_V.t() @ V.grad)

    def active_parameters(self):
        if len(self.U) == 0:
            return []
        if self.forms and self.forms[-1] == 'ba':
            return [self.U[-1], self.V[-1]]
        return [self.U[-1], self.V[-1], self.S[-1]]


def convert_linear_to_owlora(model, skip_names=("classifier",), min_out_features=2):
    """Replace every eligible ``nn.Linear`` of ``model`` in place."""
    replaced = {}
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            if any(s in full for s in skip_names):
                continue
            if type(child) is not nn.Linear or child.out_features < min_out_features:
                continue
            new = OWLoRALinear(child.in_features, child.out_features,
                               bias=child.bias is not None).to(child.weight.device)
            new.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                new.bias.data.copy_(child.bias.data)
            setattr(parent, child_name, new)
            replaced[full] = new
    return replaced
