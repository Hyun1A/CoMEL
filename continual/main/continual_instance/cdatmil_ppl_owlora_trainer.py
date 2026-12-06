"""CoMEL = GDAT + BPPL + OWLoRA."""
import torch

from main.continual_instance.cdatmil_ppl_ft_trainer import CDATMIL_PPL_FT_Trainer
from modules.cl_modules.lora import OWLoRALinear, convert_linear_to_owlora


class CDATMIL_PPL_OWLoRA_Trainer(CDATMIL_PPL_FT_Trainer):

    def __init__(self, args, fold, tasks):
        super().__init__(args, fold, tasks)
        # out_features == 1 is the attention's final projection: a rank-1 adapter
        # there is the full parameterisation, and without it the model cannot
        # change how peaked its attention is when the next organ arrives.
        self.owlora_layers = convert_linear_to_owlora(
            self.model, min_out_features=1 if args.owlora_adapt_attn_out else 2)
        self.model.to(self.device)
        print(f'[OWLoRA] adapting {len(self.owlora_layers)} linear layers: '
              f'{sorted(self.owlora_layers)}', flush=True)

    # --------------------------------------------------------------- tasks
    def before_task(self, task_idx):
        if task_idx > 0:
            for name, layer in self.owlora_layers.items():
                rank = self.args.rank * 3 if 'qkv' in name else self.args.rank
                layer.add_adapter(rank, form=self.args.lora_form)
        super().before_task(task_idx)

    def after_task(self, task_idx):
        if task_idx == 0:
            ranks = [layer.fold_initial_basis(self.args.eps_singular,
                                              append_basis=bool(self.args.owlora_proj_initial))
                     for layer in self.owlora_layers.values()]
            print(f'[OWLoRA] first-task SVD ranks: min {min(ranks)} max {max(ranks)}', flush=True)
        else:
            for layer in self.owlora_layers.values():
                layer.freeze_last_adapter()

    def set_optimizer(self):
        if self.current_task > 0:
            # only the current adapter and the current head are learnable
            for p in self.model.parameters():
                p.requires_grad_(False)
            for layer in self.owlora_layers.values():
                for p in layer.active_parameters():
                    p.requires_grad_(True)
            for p in self.model.classifier[-1].parameters():
                p.requires_grad_(True)
        super().set_optimizer()

    # --------------------------------------------------------------- losses
    def compute_loss(self, features, y, coords, epoch):
        loss, correct = super().compute_loss(features, y, coords, epoch)
        if self.current_task > 0 and self.args.lambda3 > 0:
            penalty = 0.
            for layer in self.owlora_layers.values():
                term = layer.intra_ortho_loss()
                if term is not None:
                    penalty = penalty + term
            loss = loss + self.args.lambda3 * penalty
        return loss, correct

    def post_backward(self):
        if self.current_task == 0 or self.args.no_grad_proj:
            return
        for layer in self.owlora_layers.values():
            layer.project_grads()
