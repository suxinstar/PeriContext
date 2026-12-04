from .STFE import stfe
from .hyperd_ablation_base import HyperDAblationBase


class HyperDWoCoT(HyperDAblationBase):
    def __init__(self, **model_args):
        super().__init__(**model_args)
        self.stfe = stfe(
            self.num_nodes,
            self.seq_len,
            self.pred_len,
            self.embed_size,
            self.hidden_size,
            self.fc_hidden_size,
            use_cot_branch=False,
            cot_kernel_size=3,
        )

