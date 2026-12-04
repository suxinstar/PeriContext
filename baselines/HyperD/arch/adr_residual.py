import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# ADR (Advection-Diffusion-Reaction) residual branch.
#
# Motivation: the residual component (residual_in = x - S_in) is the NON-periodic
# part of the traffic signal -- incident shocks, congestion waves, spillover,
# weather anomalies. Physically this is a quantity that is *transported* along
# the directed road network (advection), *spills over* to neighbours (diffusion),
# and is *locally created/dissipated* by incidents (reaction). We therefore
# evolve the residual field on the road graph with a few explicit Euler steps of
#     dh/dt = c_a * Advection(h) + c_d * Diffusion(h) + c_r * Reaction(h)
# instead of the previous node-agnostic global-frequency filter. This is
# explicitly NON-frequency-based and graph-aware, orthogonal to the periodic
# branch (which handles the frequency/periodic regularities).
#
# Interface matches the old ``stfe``: (B, T, N) -> (B, pred_len, N).
# ---------------------------------------------------------------------------


def _row_normalize(A: torch.Tensor) -> torch.Tensor:
    """Row-normalise a (N, N) matrix into a row-stochastic transport operator."""
    A = A.clamp(min=0.0)
    deg = A.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return A / deg


class _ReactionMLP(nn.Module):
    """Per-node local nonlinear reaction term (incident birth / decay)."""
    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        hidden = max(2 * channels, 8)
        self.net = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, channels),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:   # h: (B, N, C)
        return self.net(h)


class _AdaptiveGraph(nn.Module):
    """
    Data-driven adaptive adjacency (Graph-WaveNet / AGCRN style): learn node
    embeddings E1, E2 (N, d); adaptive transport A_adp = softmax(relu(E1 @ E2^T)).
    Captures incident-driven couplings the static road graph misses ("the graph
    reconfigures under an incident"), complementing the fixed transition ops.
    """
    def __init__(self, num_nodes: int, emb_dim: int = 10):
        super().__init__()
        self.E1 = nn.Parameter(torch.randn(num_nodes, emb_dim) * 0.05)
        self.E2 = nn.Parameter(torch.randn(num_nodes, emb_dim) * 0.05)

    def forward(self) -> torch.Tensor:
        A = F.relu(self.E1 @ self.E2.t())
        return F.softmax(A, dim=1)   # row-stochastic transport operator


class ADRResidualBranch(nn.Module):
    """
    Advection-Diffusion-Reaction propagation module for the residual branch.

      encode:   (B, T, N) --transpose--> (B, N, T) --Linear--> h0 (B, N, C)
      evolve:   for k in range(n_steps):
                    adv  = g_f*(P_fwd@h - h) + g_b*(P_bwd@h - h)   # directed transport
                    diff = -L@h                                    # neighbour spillover
                    react= MLP_k(h)                                # local birth/decay
                    h    = LN( h + dt*(c_a*adv + c_d*diff + c_r*react) )
      decode:   h (B, N, C) --Linear--> (B, N, pred_len) --transpose--> (B, pred_len, N)

    Graph operators (P_fwd, P_bwd, L) are fixed buffers built from the road-network
    adjacency; only the mixing coefficients, reaction MLPs and encode/decode are
    learned. Coefficients use softplus so they stay non-negative and start small.
    """

    def __init__(self, num_nodes, seq_len, pred_len, embed_size,
                 adj_fwd=None, adj_bwd=None, adj_lap=None,
                 n_steps: int = 4, dt: float = 1.0, dropout: float = 0.1,
                 use_adaptive: bool = True, adp_emb_dim: int = 10,
                 stable: bool = False, step_clip: float = 3.0):
        super().__init__()
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_steps = n_steps
        self.dt = dt
        self.use_adaptive = use_adaptive
        # ---- tail stabilization (default off -> identical to original ADR) ----
        # Motivation: inference-level analysis showed ADR is competitive up to the
        # 99th target percentile but its errors become *high-variance* (not biased)
        # on the top-1% extreme-traffic points -- the explicit-Euler evolution plus
        # per-step LayerNorm (which discards per-node residual magnitude) is
        # ill-conditioned on OOD extremes. Two remedies, both magnitude-aware:
        #   (a) linear skip: a well-conditioned direct path from the raw residual
        #       to the output, so extremes are not forced through the norm
        #       bottleneck; the ADR dynamics only add a correction.
        #   (b) soft-bounded step: tanh soft-clip on each Euler update so a rare
        #       extreme cannot inject an unbounded erratic step.
        self.stable = bool(stable)
        self.step_clip = float(step_clip)
        C = embed_size

        # ---- graph transport / diffusion operators (fixed buffers) ----
        if adj_fwd is None or adj_bwd is None:
            eye = torch.eye(num_nodes)
            adj_fwd = eye if adj_fwd is None else adj_fwd
            adj_bwd = eye if adj_bwd is None else adj_bwd
        P_fwd = _row_normalize(torch.as_tensor(adj_fwd).float())
        P_bwd = _row_normalize(torch.as_tensor(adj_bwd).float())
        if adj_lap is None:
            # symmetric normalised laplacian fallback from (fwd+bwd)/2
            A = 0.5 * (P_fwd + P_bwd)
            L = torch.eye(num_nodes) - A
        else:
            L = torch.as_tensor(adj_lap).float()
        self.register_buffer("P_fwd", P_fwd)
        self.register_buffer("P_bwd", P_bwd)
        self.register_buffer("L", L)

        # ---- encode / decode ----
        self.encode = nn.Linear(seq_len, C)
        self.decode = nn.Linear(C, pred_len)
        self.in_norm = nn.LayerNorm(C)

        # ---- adaptive graph (data-driven transport) ----
        if use_adaptive:
            self.adaptive = _AdaptiveGraph(num_nodes, emb_dim=adp_emb_dim)
            self.g_adp = nn.Parameter(torch.zeros(1))   # adaptive advection gate
        else:
            self.adaptive = None

        # ---- learnable dynamics ----
        self.g_f = nn.Parameter(torch.zeros(1))   # forward advection gate
        self.g_b = nn.Parameter(torch.zeros(1))   # backward advection gate
        # raw coefficients; softplus -> ~0.31 at init (small but non-zero)
        self.c_a = nn.Parameter(torch.full((1,), -1.0))
        self.c_d = nn.Parameter(torch.full((1,), -1.0))
        self.c_r = nn.Parameter(torch.full((1,), -1.0))
        self.reactions = nn.ModuleList([_ReactionMLP(C, dropout) for _ in range(n_steps)])
        # per-step channel mixing (adds representational capacity between steps)
        self.mixers = nn.ModuleList([nn.Linear(C, C) for _ in range(n_steps)])
        self.norms = nn.ModuleList([nn.LayerNorm(C) for _ in range(n_steps)])
        self.drop = nn.Dropout(dropout)

        # ---- tail stabilization modules (only used when self.stable) ----
        if self.stable:
            # magnitude-preserving direct path: seq_len -> pred_len per node.
            # Zero-init the *gate* so training starts at the original ADR output
            # (no degradation) and the model opens the skip only as useful.
            self.skip = nn.Linear(seq_len, pred_len)
            self.skip_gate = nn.Parameter(torch.zeros(1))

    def _gconv(self, P, h):   # P: (N,N), h: (B,N,C) -> (B,N,C)
        return torch.einsum('nm,bmc->bnc', P, h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, N)
        B, T, N = x.shape
        h = self.encode(x.transpose(1, 2))       # (B, N, C)
        h = self.in_norm(h)

        c_a = F.softplus(self.c_a)
        c_d = F.softplus(self.c_d)
        c_r = F.softplus(self.c_r)
        g_f = torch.tanh(self.g_f)
        g_b = torch.tanh(self.g_b)

        P_adp = self.adaptive() if self.adaptive is not None else None
        g_adp = torch.tanh(self.g_adp) if self.adaptive is not None else None

        for k in range(self.n_steps):
            adv = g_f * (self._gconv(self.P_fwd, h) - h) + \
                  g_b * (self._gconv(self.P_bwd, h) - h)     # directed transport
            if P_adp is not None:
                adv = adv + g_adp * (self._gconv(P_adp, h) - h)   # adaptive transport
            diff = -self._gconv(self.L, h)                    # neighbour spillover
            react = self.reactions[k](h)                      # local birth/decay
            update = c_a * adv + c_d * diff + c_r * react
            update = self.mixers[k](update)                   # channel mixing
            if self.stable:
                # soft-bounded Euler step: a rare extreme cannot inject an
                # unbounded, erratic update. tanh saturates smoothly, so the
                # in-distribution regime (|update| << clip) is left ~unchanged.
                update = self.step_clip * torch.tanh(update / self.step_clip)
            h = self.norms[k](h + self.dt * self.drop(update))

        out = self.decode(h)                     # (B, N, pred_len)
        if self.stable:
            # magnitude-preserving direct path from the raw residual input.
            # Gate is zero-init -> output starts identical to the base ADR.
            skip = self.skip(x.transpose(1, 2))              # (B, N, pred_len)
            out = out + torch.tanh(self.skip_gate) * skip
        return out.transpose(1, 2)               # (B, pred_len, N)


# ---------------------------------------------------------------------------
# Gated residual mixture: g * ADR + (1 - g) * fftmsc.
#
# Motivation (four-dataset evidence): the ADR physical-transport branch and the
# fftmsc frequency branch are dataset-dependent -- ADR wins on PEMS04, ties on
# PEMS08, and *loses* (RMSE) on PEMS03/PEMS07. Hard-replacing one with the other
# forces a single global choice. Instead we run BOTH branches in parallel and
# learn a per-node (optionally per-instance) mixing weight g in [0,1], so the
# model can lean on ADR where it helps and fall back to fftmsc where it hurts --
# targeting the "union of both" rather than either alone.
#
# Init is deliberately fftmsc-favoring (gate_init < 0 -> sigmoid(g) small): the
# baseline is the safer branch on 3/4 datasets, so training starts essentially
# at the fftmsc output and only opens the ADR gate where it earns its keep. This
# makes the mixture a no-regret superset of the baseline at initialisation.
# ---------------------------------------------------------------------------
class GatedResidualMix(nn.Module):
    """
    Wraps a frequency branch (fftmsc ``stfe``) and a physical branch
    (``ADRResidualBranch``); both map (B, T, N) -> (B, pred_len, N). Output is

        g_node (+ g_inst) -> g in (0,1);  y = g * adr + (1 - g) * fft

    * per-node gate: a learned scalar logit per node -- captures the *static*
      "which road segments obey physical transport vs. periodic/frequency
      structure" split that the per-dataset evidence implies.
    * per-instance gate (optional): a small MLP on a summary of the current
      residual window adds a *dynamic* per-sample nudge, zero-init so it starts
      as pure per-node.

    The gate is broadcast over the pred_len horizon. ``gate_init`` biases the
    per-node logit (default -1.5 -> g0 ~= 0.18, fftmsc-favoring).
    """

    def __init__(self, fft_branch: nn.Module, adr_branch: nn.Module,
                 num_nodes: int, seq_len: int,
                 gate_init: float = -1.5, per_instance: bool = True,
                 inst_hidden: int = 16):
        super().__init__()
        self.fft = fft_branch
        self.adr = adr_branch
        self.num_nodes = num_nodes
        self.per_instance = bool(per_instance)

        # static per-node mixing logit, fftmsc-favoring init
        self.gate_node = nn.Parameter(torch.full((num_nodes,), float(gate_init)))

        if self.per_instance:
            # dynamic per-node nudge from a summary of the current window.
            # summary = per-node [mean, std, last] of residual_in over time.
            self.inst = nn.Sequential(
                nn.Linear(3, inst_hidden),
                nn.GELU(),
                nn.Linear(inst_hidden, 1),
            )
            # zero-init final layer -> starts as pure per-node gate (no nudge)
            nn.init.zeros_(self.inst[-1].weight)
            nn.init.zeros_(self.inst[-1].bias)
        else:
            self.inst = None

        self._last_gate = None   # for inspection/logging

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, N) == residual_in
        fft_out = self.fft(x)                     # (B, pred_len, N)
        adr_out = self.adr(x)                     # (B, pred_len, N)

        logit = self.gate_node.view(1, self.num_nodes)          # (1, N)
        if self.inst is not None:
            summ = torch.stack([x.mean(dim=1), x.std(dim=1), x[:, -1, :]], dim=-1)  # (B, N, 3)
            logit = logit + self.inst(summ).squeeze(-1)          # (B, N)
        g = torch.sigmoid(logit).unsqueeze(1)                    # (B|1, 1, N)
        self._last_gate = g.detach()

        return g * adr_out + (1.0 - g) * fft_out
