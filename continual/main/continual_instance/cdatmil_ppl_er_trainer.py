"""Experience Replay on top of GDAT+BPPL (buffer measured in WSIs)."""
import torch

from cl_utils.buffer import Buffer
from main.continual_instance.cdatmil_ppl_ft_trainer import CDATMIL_PPL_FT_Trainer


class CDATMIL_PPL_ER_Trainer(CDATMIL_PPL_FT_Trainer):

    def __init__(self, args, fold, tasks):
        super().__init__(args, fold, tasks)
        self.buffer = Buffer(args.buffer_size, self.device)

    def observe(self, features, y, coords, epoch):
        with self.amp_ctx():
            loss, correct = self.compute_loss(features, y, coords, epoch)
            if not self.buffer.is_empty():
                for buf_feat, buf_label in self.buffer.get_data(1):
                    buf_y = torch.tensor([buf_label], device=self.device)
                    buf_loss, _ = self.compute_loss(buf_feat, buf_y, None, epoch)
                    loss = loss + buf_loss
        self.backward_step(loss)
        self.buffer.add_data(features, int(y.item()))
        return loss.detach(), correct
