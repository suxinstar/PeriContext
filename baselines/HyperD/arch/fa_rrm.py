"""
Frequency-Aware Residual Representation Module (FA-RRM)
=======================================================
将 TimesNet 的 L → L+T → 2D 思想融入 HyperD 残差分支，
替换原来的 STFE（仅做 1D 频域 C-MLP + 线性投影）。

四步流程
--------
Step 1  Temporal Extension
        (B, T1, N) --Linear--> (B, T1+T2, N)
        让模型先以历史残差为基础"猜测"完整序列，为 2D 重构提供足够的周期对齐长度。

Step 2  2D Periodicity Reshaping
        对扩展序列做 FFT，取 Top-k 短波频率，
        按各自周期 P 将 1D 时序重塑为 (B, N, num_periods, P) 的 2D 张量。
        行方向 = 周期间变化 (inter-period)；列方向 = 周期内变化 (intra-period)。

Step 3  2D Inception Conv + 频率幅值加权融合
        在 2D 特征图上用多尺度 Inception Conv 提取局部拥塞的"消散过程"和"涟漪效应"，
        再以 FFT 幅值作为各周期分支的自适应权重进行加权求和。

Step 4  Truncation to Future
        展平 1D 后直接截取最后 T2 步作为残差预测 R^out。

接口（与原 stfe 完全相同）
--------------------------
  输入  x : (B, seq_len,  N)
  输出    : (B, pred_len, N)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _fft_for_period(x: torch.Tensor, k: int):
    """
    x: (B, T, N)
    返回:
      period_list  : ndarray (k,)  Top-k 周期长度（整数，≥1）
      period_weight: Tensor  (B, k) 对应频率幅值（未归一化，用于后续 softmax 加权）
    """
    xf = torch.fft.rfft(x, dim=1)               # (B, F, N)  F = T//2 + 1
    freq_amp = abs(xf).mean(0).mean(-1)          # (F,)  跨 batch & node 平均
    freq_amp[0] = 0                              # 去直流分量
    k = min(k, freq_amp.shape[0] - 1)           # 防止 k 超出频率数量
    _, top_idx = torch.topk(freq_amp, k)
    top_np = top_idx.detach().cpu().numpy()
    T = x.shape[1]
    period_list = np.maximum(T // np.maximum(top_np, 1), 1)  # clip 防零
    period_weight = abs(xf).mean(-1)[:, top_idx]             # (B, k)
    return period_list, period_weight


class _InceptionBlock(nn.Module):
    """
    多尺度 2D Inception 卷积块（与 TimesNet Inception_Block_V1 一致）。
    输入 / 输出均为 (B, C, H, W)。
    """

    def __init__(self, in_channels: int, out_channels: int, num_kernels: int = 6):
        super().__init__()
        self.kernels = nn.ModuleList([
            nn.Conv2d(in_channels, out_channels,
                      kernel_size=2 * i + 1, padding=i)
            for i in range(num_kernels)
        ])
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([k(x) for k in self.kernels], dim=-1).mean(-1)


class FARRM(nn.Module):
    """
    Frequency-Aware Residual Representation Module。

    参数
    ----
    num_nodes   : int  节点数 N
    seq_len     : int  输入历史长度 T1
    pred_len    : int  输出预测长度 T2
    top_k       : int  FFT 保留的 Top-k 频率（默认 3）
    d_ff        : int  Inception 中间通道数（默认 = num_nodes）
    num_kernels : int  Inception 卷积核数量（默认 6）
    """

    def __init__(self, num_nodes: int, seq_len: int, pred_len: int,
                 top_k: int = 3, d_ff: int = None, num_kernels: int = 6):
        super().__init__()
        self.seq_len  = seq_len
        self.pred_len = pred_len
        self.top_k    = top_k
        d_ff = d_ff or num_nodes

        # Step 1: Temporal Extension  T1 → T1+T2
        self.predict_linear = nn.Linear(seq_len, seq_len + pred_len)

        # Step 3: 2D Inception Conv  (B, N, num_p, P) → (B, N, num_p, P)
        self.conv = nn.Sequential(
            _InceptionBlock(num_nodes, d_ff, num_kernels),
            nn.GELU(),
            _InceptionBlock(d_ff, num_nodes, num_kernels),
        )

        # 残差归一化
        self.norm = nn.LayerNorm(num_nodes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, seq_len, N)
        →   (B, pred_len, N)
        """
        B, T1, N = x.shape
        T = T1 + self.pred_len

        # ── Step 1: Temporal Extension ──────────────────────────────────────
        # (B, T1, N) → (B, N, T1) → Linear → (B, N, T) → (B, T, N)
        x_ext = self.predict_linear(x.permute(0, 2, 1)).permute(0, 2, 1)  # (B, T, N)

        # ── Step 2: FFT → Top-k 周期 ─────────────────────────────────────────
        period_list, period_weight = _fft_for_period(x_ext, self.top_k)

        # ── Step 3: 2D Reshape + Conv + 加权聚合 ─────────────────────────────
        res = []
        for i in range(self.top_k):
            period = int(period_list[i])

            # 补零使 T 整除 period
            if T % period != 0:
                pad_len = ((T // period) + 1) * period - T
                pad = torch.zeros(B, pad_len, N, device=x.device, dtype=x.dtype)
                out = torch.cat([x_ext, pad], dim=1)   # (B, T+pad, N)
                length = T + pad_len
            else:
                out = x_ext
                length = T

            num_p = length // period
            # 1D → 2D: (B, T+pad, N) → (B, num_p, P, N) → (B, N, num_p, P)
            out = out.reshape(B, num_p, period, N).permute(0, 3, 1, 2).contiguous()

            # 2D Inception Conv（捕获 inter/intra-period 局部结构）
            out = self.conv(out)                        # (B, N, num_p, P)

            # 2D → 1D: (B, N, num_p, P) → (B, num_p*P, N) → (B, T, N)
            out = out.permute(0, 2, 3, 1).reshape(B, -1, N)[:, :T, :]
            res.append(out)

        res = torch.stack(res, dim=-1)                  # (B, T, N, K)

        # 频率幅值自适应加权
        w = F.softmax(period_weight, dim=1)             # (B, K)
        w = w.unsqueeze(1).unsqueeze(1).expand(B, T, N, self.top_k)
        out = (res * w).sum(-1)                         # (B, T, N)

        # 残差连接 + LayerNorm
        out = self.norm(out + x_ext)                    # (B, T, N)

        # ── Step 4: Truncation to Future ────────────────────────────────────
        return out[:, -self.pred_len:, :]               # (B, pred_len, N)
