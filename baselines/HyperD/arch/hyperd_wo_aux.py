from .hyperd_ablation_base import HyperDAblationBase


class HyperDWoAUX(HyperDAblationBase):
    def compute_aux_loss(self, y, S_out, residual_out):
        return y.new_tensor(0.0)

