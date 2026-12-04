from .hyperd_ablation_base import HyperDAblationBase


class HyperDWoBIE(HyperDAblationBase):
    def build_periodic_input(self, index_daily, index_weekly):
        S_D_in = self.daily_emb(index_daily, self.seq_len)
        S_W_in = self.weekly_emb(index_weekly, self.seq_len)
        S_in = S_D_in + S_W_in
        return S_D_in, S_W_in, S_in

    def build_periodic_output(self, index_daily, index_weekly):
        S_D_out = self.daily_emb((index_daily + self.seq_len) % self.daily_len, self.pred_len)
        S_W_out = self.weekly_emb((index_weekly + self.seq_len) % self.weekly_len, self.pred_len)
        S_out = S_D_out + S_W_out
        return S_D_out, S_W_out, S_out

