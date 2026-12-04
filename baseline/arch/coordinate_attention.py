import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordinateAttention(nn.Module):
    """
    Coordinate Attention for periodic embedding tensors of shape (L, N).

    Pools along the spatial axis (N) to obtain a temporal profile and along
    the temporal axis (L) to obtain a spatial profile.  The two profiles are
    jointly encoded and decoded into separate temporal and spatial sigmoid
    attention maps, then applied multiplicatively to the input.
    """

    def __init__(self, num_nodes: int, reduction: int = 4, dropout: float = 0.3):
        super().__init__()
        mid = max(num_nodes // reduction, 8)
        self.encode = nn.Sequential(
            nn.Linear(num_nodes, mid),
            nn.ReLU(inplace=True),
        )
        self.decode_t = nn.Linear(mid, num_nodes)
        self.decode_s = nn.Linear(mid, num_nodes)
        self.drop = nn.Dropout(dropout)
        self.ca_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (L, N)
        # Temporal context: each time-step's mean across nodes → (L, 1) → (L, N)
        t_ctx = x.mean(dim=1, keepdim=True).expand_as(x)
        # Spatial context: each node's mean across time → (1, N) → (L, N)
        s_ctx = x.mean(dim=0, keepdim=True).expand_as(x)

        ctx = F.relu(t_ctx + s_ctx)          # (L, N) joint coordinate context
        enc = self.drop(self.encode(ctx))    # (L, mid)

        attn_t = torch.sigmoid(self.decode_t(enc))   # (L, N) temporal attention
        attn_s = torch.sigmoid(self.decode_s(enc))   # (L, N) spatial attention

        # Residual blend: gentle CA modulation, ca_scale starts at 0.1
        delta = x * attn_t * attn_s - x
        return x + self.ca_scale * delta
