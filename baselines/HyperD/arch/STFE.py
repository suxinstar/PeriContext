import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# TripletAttention 组件（适配 (B, C, H, W) 输入）
# ---------------------------------------------------------------------------

class _ZPool(nn.Module):
    """沿 dim=1 做全局最大池化和平均池化后拼接，输出通道数从 C 变为 2。"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.max(dim=1, keepdim=True)[0],
                          x.mean(dim=1, keepdim=True)], dim=1)


class _AttGate(nn.Module):
    """ZPool → Conv2d(2→1, k=7) → Sigmoid，生成空间注意力权重并重加权输入。"""
    def __init__(self):
        super().__init__()
        self.pool = _ZPool()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.conv(self.pool(x)))


class _TripletAttention(nn.Module):
    """
    TripletAttention（输入 (B, C, H, W)）。
    三分支分别建立 C-W、C-H、H-W 的跨维度关联，平均融合后输出 (B, C, H, W)。
    C=embed_size，H=T（时间），W=N（节点）。
    """
    def __init__(self):
        super().__init__()
        self.cw = _AttGate()
        self.hc = _AttGate()
        self.hw = _AttGate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o1 = self.cw(x.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)   # C-W: rotate H↔C
        o2 = self.hc(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)   # C-H: rotate W↔C
        o3 = self.hw(x)                                            # H-W: spatial
        return (o1 + o2 + o3) / 3.0


# ---------------------------------------------------------------------------
# 多尺度时序卷积（沿 H=T 轴，depthwise，轻量）
# ---------------------------------------------------------------------------

class _MultiScaleTemporalConv(nn.Module):
    """
    对 (B, C, H, W) 的 H（时间）维度用 depthwise 卷积提取多尺度局部模式。
    k ∈ {3, 5, 7}，输出相加聚合，GroupNorm + GELU 激活。
    """
    def __init__(self, channels: int):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(channels, channels,
                      kernel_size=(k, 1), padding=(k // 2, 0),
                      groups=channels, bias=False)
            for k in (3, 5, 7)
        ])
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.norm(sum(conv(x) for conv in self.convs)))


# ---------------------------------------------------------------------------
# MSC-TripletBlock：多尺度卷积 + TripletAttention 融合块
# ---------------------------------------------------------------------------

class _MSCTripletBlock(nn.Module):
    """
    将 tokenEmb 后的嵌入特征 (B, C, H, W) 依次经过：
      1. MultiScaleTemporalConv — 提取 k={3,5,7} 的时序局部模式并聚合
      2. TripletAttention       — 三分支跨维度注意力（C-W / C-H / H-W）
      3. 残差连接 + GroupNorm + Dropout
    """
    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.msc  = _MultiScaleTemporalConv(channels)
        self.attn = _TripletAttention()
        self.norm = nn.GroupNorm(1, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.msc(x)
        s = self.attn(s)
        return self.norm(self.drop(s) + x)


# ---------------------------------------------------------------------------
# 轻量 CoT 小分支（可开关）
# ---------------------------------------------------------------------------

class _CoTAttention(nn.Module):
    """适配 STFE 的轻量 CoTAttention。输入输出均为 (B, C, H, W)。"""
    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        groups = 4 if dim % 4 == 0 else 1
        factor = 4
        hidden = max(2 * dim // factor, 8)
        self.kernel_size = kernel_size

        self.key_embed = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2,
                      groups=groups, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True)
        )
        self.value_embed = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim)
        )
        self.attention_embed = nn.Sequential(
            nn.Conv2d(2 * dim, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, kernel_size * kernel_size * dim, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs, c, h, w = x.shape
        k1 = self.key_embed(x)
        v = self.value_embed(x).view(bs, c, -1)
        y = torch.cat([k1, x], dim=1)
        att = self.attention_embed(y)
        att = att.reshape(bs, c, self.kernel_size * self.kernel_size, h, w)
        att = att.mean(2).view(bs, c, -1)
        k2 = F.softmax(att, dim=-1) * v
        k2 = k2.view(bs, c, h, w)
        return k1 + k2


class _LiteCoTBranch(nn.Module):
    """
    STFE 内的轻量 CoT 分支。
    先降维再做 CoT，再升维回 embed_size，最后 residual + norm。
    通过小瓶颈减少参数量，降低过拟合风险。
    """
    def __init__(self, channels: int, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        hidden = max(channels // 2, 8)
        self.reduce = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.cot = _CoTAttention(hidden, kernel_size=kernel_size)
        self.expand = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(1, channels)
        self.drop = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.reduce(x)
        out = self.cot(out)
        out = self.expand(out)
        return self.norm(x + self.drop(out))


# ---------------------------------------------------------------------------
# stfe（MSC-TripletAttention 增强版 + 可选 CoT 小分支）
# ---------------------------------------------------------------------------

class stfe(nn.Module):
    """
    在原 stfe 的 FFT C-MLP 基础上，保留 MSC-Triplet 主分支，
    并新增一个可开关的轻量 CoT 分支：

      tokenEmb(x) → x_emb (B, T, N, E)
           │
           ├── [FFT 路] C_MLP_s → C_MLP_t → + bias
           ├── [MSC-Triplet 路] permute→(B,E,T,N) → _MSCTripletBlock
           └── [CoT 小分支, 可选] permute→(B,E,T,N) → _LiteCoTBranch

      out = fft_out + att_out + cot_scale * cot_out
      → fc → (B, pred_len, N)

    其中 cot_scale 为零初始化的可学习系数：
    初始时几乎不影响原模型，训练中若有效则逐步利用 CoT 信息。
    """

    def __init__(self, num_nodes, seq_len, pred_len, embed_size, hidden_size, fc_hidden_size,
                 use_cot_branch: bool = False, cot_kernel_size: int = 3,
                 use_fft_path: bool = True, use_msc: bool = True):
        super(stfe, self).__init__()
        self.scale = 0.02
        self.feature_size = num_nodes
        self.seq_length = seq_len
        self.sparsity_threshold = 0.01
        self.use_cot_branch = use_cot_branch
        self.use_fft_path = use_fft_path
        self.use_msc = use_msc
        E = embed_size

        self.embeddings = nn.Parameter(torch.randn(1, E))

        self.spatial_r1 = nn.Parameter(self.scale * torch.randn(E, hidden_size))
        self.spatial_i1 = nn.Parameter(self.scale * torch.randn(E, hidden_size))
        self.spatial_rb1 = nn.Parameter(self.scale * torch.randn(hidden_size))
        self.spatial_ib1 = nn.Parameter(self.scale * torch.randn(hidden_size))
        self.spatial_r2 = nn.Parameter(self.scale * torch.randn(hidden_size, E))
        self.spatial_i2 = nn.Parameter(self.scale * torch.randn(hidden_size, E))
        self.spatial_rb2 = nn.Parameter(self.scale * torch.randn(E))
        self.spatial_ib2 = nn.Parameter(self.scale * torch.randn(E))

        self.temporal_r1 = nn.Parameter(self.scale * torch.randn(E, hidden_size))
        self.temporal_i1 = nn.Parameter(self.scale * torch.randn(E, hidden_size))
        self.temporal_rb1 = nn.Parameter(self.scale * torch.randn(hidden_size))
        self.temporal_ib1 = nn.Parameter(self.scale * torch.randn(hidden_size))
        self.temporal_r2 = nn.Parameter(self.scale * torch.randn(hidden_size, E))
        self.temporal_i2 = nn.Parameter(self.scale * torch.randn(hidden_size, E))
        self.temporal_rb2 = nn.Parameter(self.scale * torch.randn(E))
        self.temporal_ib2 = nn.Parameter(self.scale * torch.randn(E))

        self.msc_triplet = _MSCTripletBlock(channels=E, dropout=0.1)

        if self.use_cot_branch:
            self.cot_branch = _LiteCoTBranch(channels=E, kernel_size=cot_kernel_size, dropout=0.1)
            self.cot_scale = nn.Parameter(torch.zeros(1))
        else:
            self.cot_branch = None
            self.register_parameter('cot_scale', None)

        self.fc = nn.Sequential(
            nn.Linear(seq_len * E, fc_hidden_size),
            nn.LeakyReLU(),
            nn.Linear(fc_hidden_size, pred_len)
        )

    def tokenEmb(self, x):
        x = x.unsqueeze(3)
        y = self.embeddings
        return x * y

    def C_MLP_s(self, x):
        x = torch.fft.rfft(x, dim=2, norm='ortho')
        y = self.C_MLP(x, self.spatial_r1, self.spatial_i1, self.spatial_r2, self.spatial_i2,
                        self.spatial_rb1, self.spatial_rb2, self.spatial_ib1, self.spatial_ib2)
        return torch.fft.irfft(y, n=self.feature_size, dim=2, norm='ortho')

    def C_MLP_t(self, x):
        x = x.transpose(1, 2)
        x = torch.fft.rfft(x, dim=2, norm='ortho')
        y = self.C_MLP(x, self.temporal_r1, self.temporal_i1, self.temporal_r2, self.temporal_i2,
                        self.temporal_rb1, self.temporal_rb2, self.temporal_ib1, self.temporal_ib2)
        x = torch.fft.irfft(y, n=self.seq_length, dim=2, norm='ortho')
        return x.transpose(1, 2)

    def C_MLP(self, x, r1, i1, r2, i2, rb1, rb2, ib1, ib2):
        o1_real = F.relu(
            torch.einsum('bijd,df->bijf', x.real, r1) -
            torch.einsum('bijd,df->bijf', x.imag, i1) + rb1
        )
        o1_imag = F.relu(
            torch.einsum('bijd,df->bijf', x.imag, r1) +
            torch.einsum('bijd,df->bijf', x.real, i1) + ib1
        )
        o2_real = F.relu(
            torch.einsum('bijf,fd->bijd', o1_real, r2) -
            torch.einsum('bijf,fd->bijd', o1_imag, i2) + rb2
        )
        o2_imag = F.relu(
            torch.einsum('bijf,fd->bijd', o1_imag, r2) +
            torch.einsum('bijf,fd->bijd', o1_real, i2) + ib2
        )
        y = torch.stack([o2_real, o2_imag], dim=-1)
        y = F.softshrink(y, lambd=self.sparsity_threshold)
        return torch.view_as_complex(y)

    def forward(self, x):
        B, T, N = x.shape
        x_emb = self.tokenEmb(x)                                      # (B, T, N, E)
        bias = x_emb

        out = None
        if self.use_fft_path:
            fft_out = self.C_MLP_s(x_emb)
            fft_out = self.C_MLP_t(fft_out)
            fft_out = fft_out + bias                                  # (B, T, N, E)
            out = fft_out

        if self.use_msc:
            att_in = x_emb.permute(0, 3, 1, 2).contiguous()          # (B, E, T, N)
            att_out = self.msc_triplet(att_in).permute(0, 2, 3, 1)   # (B, T, N, E)
            out = att_out if out is None else out + att_out

        # Fallback so the block is never empty (both main paths ablated):
        # use the embedded input + bias as a minimal identity carrier.
        if out is None:
            out = bias

        if self.use_cot_branch and self.cot_branch is not None:
            att_in = x_emb.permute(0, 3, 1, 2).contiguous()          # (B, E, T, N)
            cot_out = self.cot_branch(att_in).permute(0, 2, 3, 1)    # (B, T, N, E)
            out = out + torch.tanh(self.cot_scale) * cot_out

        return self.fc(out.transpose(1, 2).reshape(B, N, -1)).permute(0, 2, 1)
