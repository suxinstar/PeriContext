import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

from .STFE import stfe
from .attention import SelfAttention
from .loss import dual_view_loss, residual_teacher_view
from .bie import CrossScaleBIE
from .pr_gate import PeriodResidualGate
from .kalman_geometry_loss import MaskedKalmanMainLoss
from .pems_kalman_pattern_loss import PEMSKalmanPatternLoss
from .pems_pckp_loss import make_pems_pckp_loss
from .instance_modulator import InstancePeriodicModulator
from .kaleido_dual_loss import KaleidoDualLoss
from argparse import Namespace


class Hybrid_Periodic_Pattern(nn.Module):
    def __init__(self, period_len, num_nodes, adj, init_npy_path, use_hpp=True):
        super(Hybrid_Periodic_Pattern, self).__init__()
        self.period_len = period_len
        self.num_nodes = num_nodes
        self.A = adj
        self.use_hpp = use_hpp

        self.linear1 = nn.Linear(num_nodes, num_nodes)
        self.linear2 = nn.Linear(2 * num_nodes, num_nodes)

        self.attention_t = SelfAttention(num_nodes)
        self.attention_s = SelfAttention(period_len)

        self.init_cycle(init_npy_path)

    def init_cycle(self, init_npy_path=None):
        init_data = np.load(init_npy_path)
        assert init_data.shape == (self.period_len, self.num_nodes), \
                f"Expected shape {(self.period_len, self.num_nodes)}, but got {init_data.shape}"
        self.data = nn.Parameter(torch.from_numpy(init_data).float(), requires_grad=True)

    def forward(self, index, length):
        gather_index = (index.view(-1, 1) + torch.arange(length, device=index.device).view(1, -1)) % self.period_len

        data = self.data
        # HPP enhancement: graph conv + linear + dual (temporal/spatial) attention.
        # When ablated (use_hpp=False), the periodic branch degrades to a plain
        # learnable lookup table (static template), i.e. the original DLinear-style
        # seasonal memory with no cross-node / attention enhancement.
        if self.use_hpp:
            data = torch.einsum('ln,nv->lv', (data, self.A.to(data.device)))
            data = self.linear1(data)
            data = F.relu(data)

            data_t = self.attention_t(data)
            data_s = self.attention_s(data.transpose(0, 1)).transpose(0, 1)

            data = self.linear2(torch.cat([data_t, data_s], dim=-1))

        return data[gather_index.long()]


class HyperD(nn.Module):
    def __init__(self, **model_args):
        super(HyperD, self).__init__()
        configs = Namespace(**model_args)
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.num_nodes = configs.num_nodes
        self.path_daily = configs.init_path_daily
        self.path_weekly = configs.init_path_weekly
        self.adj = configs.adj
        self.alpha = configs.alpha
        self.F_low = configs.F_low
        self.aux_warmup_epochs = getattr(configs, "aux_warmup_epochs", 5)
        self.embed_size = configs.embed_size
        self.hidden_size = configs.hidden_size
        self.fc_hidden_size = configs.fc_hidden_size
        self.daily_len = configs.time_of_day_size
        self.weekly_len = configs.day_of_week_size * self.daily_len

        self.daily_emb = Hybrid_Periodic_Pattern(period_len=self.daily_len, num_nodes=self.num_nodes, adj=self.adj,
                                                 init_npy_path=self.path_daily,
                                                 use_hpp=bool(getattr(configs, "use_hpp", True)))
        self.weekly_emb = Hybrid_Periodic_Pattern(period_len=self.weekly_len, num_nodes=self.num_nodes, adj=self.adj,
                                                  init_npy_path=self.path_weekly,
                                                  use_hpp=bool(getattr(configs, "use_hpp", True)))

        # Ablation switches (all default to the FULL model behaviour, so an
        # unmodified config reproduces the reported final model byte-for-byte).
        self.use_cot   = bool(getattr(configs, "use_cot", True))     # STFE CoT branch
        self.use_fft   = bool(getattr(configs, "use_fft", True))     # STFE FFT spectral path
        self.use_msc   = bool(getattr(configs, "use_msc", True))     # STFE MSC-Triplet path
        self.use_bie   = bool(getattr(configs, "use_bie", True))     # cross-scale BIE
        self.use_hpp   = bool(getattr(configs, "use_hpp", True))     # HPP graph/attn enhance
        # P0-1 calendar-index alignment fix. Default False = original (offset)
        # behaviour so every existing config/checkpoint reproduces byte-for-byte.
        # When True, the length-L template lookup is anchored at the FIRST history
        # index instead of the LAST, so S_in/S_out align with the true X/Y windows
        # (removes the +（L-1) = 55min shift). Only set True in the P0-1 probe configs.
        self.use_index_fix = bool(getattr(configs, "use_index_fix", False))

        # Residual branch. Default = original FreTS-style stfe (freq-domain).
        # When use_mix=True, run BOTH the fftmsc stfe AND the ADR physical
        # graph-transport branch in parallel and learn a per-node (+per-instance)
        # gate g -> y = g*ADR + (1-g)*fftmsc. Init is fftmsc-favoring so the
        # mixture starts as a no-regret superset of the baseline and only opens
        # the ADR gate where it earns its keep (targets the union of both,
        # directly addressing the dataset-dependence of a hard ADR<->fftmsc swap).
        self.use_mix = bool(getattr(configs, "use_mix", False))
        _fft = stfe(self.num_nodes, self.seq_len, self.pred_len,
                    self.embed_size, self.hidden_size, self.fc_hidden_size,
                    use_cot_branch=self.use_cot, cot_kernel_size=3,
                    use_fft_path=self.use_fft, use_msc=self.use_msc)
        if self.use_mix:
            from .adr_residual import ADRResidualBranch, GatedResidualMix
            _adr = ADRResidualBranch(
                self.num_nodes, self.seq_len, self.pred_len, self.embed_size,
                adj_fwd=getattr(configs, "adj_fwd", None),
                adj_bwd=getattr(configs, "adj_bwd", None),
                adj_lap=getattr(configs, "adj_lap", self.adj),
                n_steps=getattr(configs, "adr_steps", 4),
                dt=getattr(configs, "adr_dt", 1.0),
                dropout=getattr(configs, "adr_dropout", 0.1),
                use_adaptive=getattr(configs, "adr_use_adaptive", True),
                adp_emb_dim=getattr(configs, "adr_adp_emb_dim", 10),
                stable=getattr(configs, "adr_stable", False),
                step_clip=getattr(configs, "adr_step_clip", 3.0),
            )
            self.stfe = GatedResidualMix(
                _fft, _adr, self.num_nodes, self.seq_len,
                gate_init=getattr(configs, "mix_gate_init", -1.5),
                per_instance=getattr(configs, "mix_per_instance", True),
                inst_hidden=getattr(configs, "mix_inst_hidden", 16),
            )
        else:
            self.stfe = _fft

        self.bie = CrossScaleBIE(self.num_nodes)

        # ---- Instance-Adaptive Periodic Modulation (IAM) -------------------
        # The periodic branch (daily/weekly emb) only looks up a static template
        # by time index — it never sees the current input window, so it cannot
        # react to today's anomalies (accidents/weather shifting the whole day).
        # IAM adds a FiLM-style per-sample, per-node modulation on the periodic
        # output S_out, conditioned on the de-periodised residual residual_in
        # (= x - S_in), which directly encodes "how far this window deviates from
        # the normal template". Zero-init -> starts as identity (no degradation).
        self.use_iam = bool(getattr(configs, "use_iam", True))
        if self.use_iam:
            self.iam = InstancePeriodicModulator(
                seq_len=self.seq_len,
                num_nodes=self.num_nodes,
                hidden=getattr(configs, "iam_hidden", 32),
                per_horizon=getattr(configs, "iam_per_horizon", False),
                pred_len=self.pred_len,
            )
        else:
            self.iam = None

        # Period-Residual gated fusion head. Replaces the hard add
        # ``y = residual_out + S_out`` with a conditional gate + calibration.
        # DISABLED by default: in PEMS04 testing it overfit and worsened MAE by
        # ~0.9. Kept for reference / future ablation but off unless explicitly on.
        self.use_pr_gate = bool(getattr(configs, "use_pr_gate", False))
        if self.use_pr_gate:
            self.pr_gate = PeriodResidualGate(
                num_nodes=self.num_nodes,
                pred_len=self.pred_len,
                gate_bias_init=getattr(configs, "pr_gate_bias_init", 8.0),
                per_horizon=getattr(configs, "pr_gate_per_horizon", False),
            )
        else:
            self.pr_gate = None

        # ---- Auxiliary PEMS Kalman-Pattern loss (the new idea) -------------
        # Adds the *new* structural terms from PEMSKalmanPatternLoss — Kalman
        # innovation (residual propagation across horizons), frequency-pattern,
        # and difference/trend — on top of the verified pipeline. Crucially:
        #   * point_weight is forced to 0 here: point accuracy is already the
        #     runner's masked_mae main loss (original scale, null-safe). We do
        #     NOT duplicate it.
        #   * computed in NORMALISED scale inside forward() (same place as
        #     dual_view_loss), where data is ~N(0,1) and the documented weights
        #     (kalman=1.0 etc.) are calibrated to apply. Running it on the
        #     original PEMS scale (~hundreds) would let the squared terms blow up.
        #   * train-only + warmup, like the existing dual_view aux.
        self.use_pkp = bool(getattr(configs, "use_pkp", True))
        self.pkp_weight = float(getattr(configs, "pkp_weight", 1.0))
        self.pkp_warmup_epochs = int(getattr(configs, "pkp_warmup_epochs", 5))
        if self.use_pkp:
            self.pkp_loss = PEMSKalmanPatternLoss(
                preset=getattr(configs, "pkp_preset", "pems12"),
                point=getattr(configs, "pkp_point", "mse"),
                point_weight=0.0,  # point handled by runner's masked_mae
                kalman_weight=getattr(configs, "pkp_kalman_weight", None),
                freq_weight=getattr(configs, "pkp_freq_weight", None),
                diff_weight=getattr(configs, "pkp_diff_weight", None),
                phi=getattr(configs, "pkp_phi", 0.88),
            )
        else:
            self.pkp_loss = None

        # ---- Auxiliary PEMS PCKP loss (the newest idea) -------------------
        # Pattern-Conditioned Kalman Precision. Unlike PKP (fixed phi=0.88, no
        # learnable params), PCKP *learns* an instance-conditioned AR(1) phi(z)
        # and a positive spectral pattern-precision S(z) in DCT/FFT coords, where
        # z is encoded from history x + stop-grad prediction. It penalises the
        # whitened-innovation spectrum and the raw-residual spectrum. This is the
        # loss-level analogue of the IAM thesis (instance-adaptive > fixed).
        # Same integration discipline as PKP:
        #   * point_weight forced to 0 -> point stays the runner's masked_mae.
        #   * computed in NORMALISED scale inside forward() (y vs target, ~N(0,1)),
        #     where the preset weights (residual_precision=10 etc.) are calibrated.
        #   * train-only + warmup. PCKP has its OWN learnable params (~15k); they
        #     are sub-modules of HyperD so they enter model.parameters() and are
        #     optimised by the runner's optimizer alongside the model.
        #   * history = the normalised input window x (= history_data[...,0]),
        #     shape [B, L, N] -> x_time_dim=1, y_time_dim=1.
        self.use_pckp = bool(getattr(configs, "use_pckp", False))
        self.pckp_weight = float(getattr(configs, "pckp_weight", 1.0))
        self.pckp_warmup_epochs = int(getattr(configs, "pckp_warmup_epochs", 5))
        if self.use_pckp:
            self.pckp_loss = make_pems_pckp_loss(
                pred_len=self.pred_len,
                preset=getattr(configs, "pckp_preset", "pems_dct"),
                point_weight=0.0,  # point handled by runner's masked_mae
                y_time_dim=1,
                x_time_dim=1,
            )
        else:
            self.pckp_loss = None

        # ---- Auxiliary Kaleido-Dual residual-trajectory geometry (newest) ----
        # Fuses the Kaleido idea (learn HOW the multi-step residual trajectory is
        # measured: B-correction + DCT basis F + spectral precision S) with
        # HyperD's existing Dual-View split. Unlike PCKP (applied to the final y,
        # no gain), this applies the Kaleido geometry ONLY to the Dual-View
        # *residual view* error e_res = residual_teacher - residual_out — the
        # high-freq part where AR(1) innovation / spectral structure is the
        # natural object, and where STFE does the hard work. The periodic view
        # keeps its plain smooth_l1 alignment.
        #   * train-only + warmup-ramped (baseline protected at epoch 0);
        #   * NORMALISED scale (residuals ~N(0,1)) where the small weights apply;
        #   * NO point anchor (point stays the runner's masked_mae);
        #   * geometry net sees only history x + stop-grad residual prediction;
        #   * its params are sub-modules of HyperD -> enter model.parameters().
        self.use_kdl = bool(getattr(configs, "use_kdl", False))
        self.kdl_weight = float(getattr(configs, "kdl_weight", 1.0))
        self.kdl_warmup_epochs = int(getattr(configs, "kdl_warmup_epochs", 5))
        if self.use_kdl:
            self.kdl_loss = KaleidoDualLoss(
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                rank=getattr(configs, "kdl_rank", None),
                z_dim=getattr(configs, "kdl_z_dim", 32),
                hidden=getattr(configs, "kdl_hidden", 64),
                prop_weight=getattr(configs, "kdl_prop_weight", 0.10),
                sp_weight=getattr(configs, "kdl_sp_weight", 0.05),
            )
        else:
            self.kdl_loss = None

        # Optional: Kalman geometry loss as the MAIN loss (the previous
        # "replace masked_mae" experiment). Only created when a custom runner
        # (KalmanMainLossRunner) re-binds self.loss to it. Off by default now —
        # the current pipeline uses masked_mae as the main loss with PKP as an
        # auxiliary term, so creating main_kalman would only add idle params to
        # the optimizer.
        self.use_main_kalman = bool(getattr(configs, "use_main_kalman", False))
        if self.use_main_kalman:
            self.main_kalman = MaskedKalmanMainLoss(
                point_loss=getattr(configs, "kalman_point_loss", "mae"),
                point_weight=getattr(configs, "kalman_point_weight", 1.0),
                nll_weight=getattr(configs, "kalman_nll_weight", 0.05),
                max_phi=getattr(configs, "kalman_max_phi", 0.85),
                horizon_weight_power=getattr(configs, "kalman_horizon_power", 0.5),
                max_effective_nll_weight=getattr(configs, "kalman_max_nll_weight", 0.20),
                white_weight=getattr(configs, "kalman_white_weight", 0.0),
            )
        else:
            self.main_kalman = None

    def _aux_scale(self, epoch: int, train: bool) -> float:
        if (not train) or self.alpha <= 0:
            return float(self.alpha)
        warmup_epochs = max(1, int(self.aux_warmup_epochs))
        progress = min(max(epoch + 1, 0) / warmup_epochs, 1.0)
        return float(self.alpha) * progress

    def _pkp_scale(self, epoch: int, train: bool) -> float:
        if (not train) or self.pkp_weight <= 0:
            return float(self.pkp_weight)
        warmup = max(1, int(self.pkp_warmup_epochs))
        progress = min(max(epoch + 1, 0) / warmup, 1.0)
        return float(self.pkp_weight) * progress

    def _pckp_scale(self, epoch: int, train: bool) -> float:
        if (not train) or self.pckp_weight <= 0:
            return float(self.pckp_weight)
        warmup = max(1, int(self.pckp_warmup_epochs))
        progress = min(max(epoch + 1, 0) / warmup, 1.0)
        return float(self.pckp_weight) * progress

    def _kdl_scale(self, epoch: int, train: bool) -> float:
        if (not train) or self.kdl_weight <= 0:
            return float(self.kdl_weight)
        warmup = max(1, int(self.kdl_warmup_epochs))
        progress = min(max(epoch + 1, 0) / warmup, 1.0)
        return float(self.kdl_weight) * progress

    def forward(self, history_data: torch.Tensor, future_data: torch.Tensor, batch_seen: int, epoch: int, train: bool, **kwargs):
        x = history_data[..., 0]

        # P0-1: anchor the length-L template lookup at the FIRST history step when
        # use_index_fix is on (correct alignment, S_in↔true X / S_out↔true Y), else
        # at the LAST step (original +（L-1)=55min-shifted behaviour). The S_out
        # "+ self.seq_len" below is anchor-relative, so only the step index changes.
        _anchor_step = 0 if self.use_index_fix else -1
        index_daily = history_data[..., 1] * self.daily_len
        index_daily = index_daily[:, _anchor_step, 0]
        index_weekly = history_data[..., 1] * self.daily_len + history_data[..., 2] * self.weekly_len
        index_weekly = index_weekly[:, _anchor_step, 0]

        S_D_in = self.daily_emb(index_daily, self.seq_len)
        S_W_in = self.weekly_emb(index_weekly, self.seq_len)
        x_int_in = (S_D_in + S_W_in) * 0.5
        if self.use_bie:
            S_D_in, S_W_in, _ = self.bie(S_D_in, S_W_in, x_int_in)
        S_in = S_D_in + S_W_in

        residual_in = x - S_in
        residual_out = self.stfe(residual_in)

        S_D_out = self.daily_emb((index_daily + self.seq_len) % self.daily_len, self.pred_len)
        S_W_out = self.weekly_emb((index_weekly + self.seq_len) % self.weekly_len, self.pred_len)
        x_int_out = (S_D_out + S_W_out) * 0.5
        if self.use_bie:
            S_D_out, S_W_out, _ = self.bie(S_D_out, S_W_out, x_int_out)
        S_out = S_D_out + S_W_out

        # Instance-adaptive modulation: condition the (otherwise static) periodic
        # output on the current window's de-periodised residual, so the periodic
        # component can track today's instance-level offset. Zero-init identity.
        if self.use_iam and self.iam is not None:
            S_out = self.iam(residual_in, S_out)

        if self.use_pr_gate and self.pr_gate is not None:
            y = self.pr_gate(residual_out, S_out)
        else:
            y = residual_out + S_out

        target = future_data[..., 0]

        # Auxiliary dual-view (frequency-decomposition) loss only applies during
        # training. The *main* point+geometry loss is now the Kalman loss applied
        # at the runner level (self.main_kalman, re-bound as runner.loss), on the
        # original/inverse-transformed scale. future_data[...,0] is uninitialized
        # during validation/test in the BasicTS runner, so we skip aux there.
        if train:
            loss_periodic, loss_residual = dual_view_loss(target, S_D_out, S_W_out, residual_out, self.F_low)
            aux_scale = self._aux_scale(epoch, train)
            dual_loss = (loss_periodic + loss_residual) * aux_scale

            # PEMS Kalman-Pattern auxiliary loss (Kalman innovation + frequency +
            # difference). Computed in the NORMALISED scale on the final
            # prediction y vs target — both ~N(0,1) here — so the documented
            # weights apply. point_weight=0 inside, so this never duplicates the
            # runner's masked_mae point objective. Warmup-ramped like dual_view.
            if self.use_pkp and self.pkp_loss is not None and self.pkp_weight > 0:
                pkp_scale = self._pkp_scale(epoch, train)
                if pkp_scale > 0:
                    pkp_term = self.pkp_loss(y, target)
                    if torch.isfinite(pkp_term):
                        dual_loss = dual_loss + pkp_scale * pkp_term

            # PEMS PCKP auxiliary loss. Pattern-Conditioned Kalman Precision:
            # learns instance-conditioned phi(z) and a positive spectral
            # pattern-precision S(z) (z from history x + stop-grad y), penalising
            # the whitened-innovation spectrum and the raw-residual spectrum.
            # Computed in NORMALISED scale (y vs target, ~N(0,1)) where the preset
            # weights are calibrated. history = the normalised input window x.
            # point_weight=0 inside -> never duplicates masked_mae. Warmup-ramped.
            if self.use_pckp and self.pckp_loss is not None and self.pckp_weight > 0:
                pckp_scale = self._pckp_scale(epoch, train)
                if pckp_scale > 0:
                    pckp_term = self.pckp_loss(y, target, history=x)
                    if torch.isfinite(pckp_term):
                        dual_loss = dual_loss + pckp_scale * pckp_term

            # Kaleido-Dual residual-trajectory geometry. Applies the Kaleido
            # B-correction + DCT-F + spectral-S geometry to the Dual-View
            # *residual view* error (residual_teacher - residual_out), the
            # high-freq part where AR(1) innovation / spectral structure is the
            # natural object. residual_teacher reuses the EXACT same soft FFT
            # mask as dual_view_loss, so the geometry term is consistent with the
            # point alignment. NORMALISED scale, train-only, warmup-ramped.
            if self.use_kdl and self.kdl_loss is not None and self.kdl_weight > 0:
                kdl_scale = self._kdl_scale(epoch, train)
                if kdl_scale > 0:
                    residual_teacher = residual_teacher_view(target, self.F_low)
                    kdl_term = self.kdl_loss(residual_out, residual_teacher, x)
                    if torch.isfinite(kdl_term):
                        dual_loss = dual_loss + kdl_scale * kdl_term
        else:
            dual_loss = y.new_tensor(0.0)

        return {"prediction": y.unsqueeze(-1), "dual_view_loss": dual_loss}
