"""
Period-Residual Gated Fusion Head (PR-Gate) for HyperD — slim version
=====================================================================
HyperD 的最终预测原本是周期分量与残差分量的**硬加**：

    y = residual_out + S_out            # 两条分支各算各的，无任何交互

第一版用了一个 ~8.7万参数的 MLP 门控 + delta 校准，结果在 PEMS04 上严重过拟合
（train/MAE 猛降但 val/MAE 卡死，early-stop，overall MAE 18.1 → 19.0）。诊断：
出口处的硬加其实是一种**有益的结构约束**，强行用大容量 MLP 放开自由度反而打开
了过拟合的口子。

本版大幅缩容为**逐节点标量门控**：每个节点学一个标量 g_n ∈ (0,1)，

    y[:, :, n] = S_out[:, :, n] + g_n * residual_out[:, :, n]

参数量从 ~8.7万 降到 N（PEMS04: 307）。它只允许模型在**节点粒度**上学到
“这个节点的残差修正该整体信多少”——周期极稳的节点可把 g 压低以抑噪，
周期模板易失准的节点保持 g≈1。没有跨节点全连接、没有逐样本 MLP，
因此几乎没有记忆训练集的能力。

**零初始化保护**：raw_g 初始化为较大正数 → 初始 g = sigmoid(raw_g) ≈ 1，
该头初始精确退化为 ``y = S_out + residual_out``，不劣化已验证的 baseline。

形状全程 ``[B, P, N]``（P=pred_len, N=num_nodes），不触碰任何分支内部。
"""

import torch
import torch.nn as nn


class PeriodResidualGate(nn.Module):
    """周期-残差逐节点标量门控融合头（slim）。

    Args:
        num_nodes:      节点数 N。
        pred_len:       预测步长 P（保留以兼容旧签名，本版未使用）。
        gate_bias_init: 门控标量初值；较大正数使初始 sigmoid≈1，退化为硬加。
        per_horizon:    若为 True，门控为 [P, N]（每个 horizon 步独立）；
                        否则为 [N]（所有步共享）。默认 False（更省参、更稳）。
    """

    def __init__(
        self,
        num_nodes: int,
        pred_len: int,
        gate_bias_init: float = 8.0,
        per_horizon: bool = False,
    ) -> None:
        super().__init__()
        self.num_nodes = num_nodes
        self.pred_len = pred_len
        self.per_horizon = bool(per_horizon)

        if self.per_horizon:
            shape = (pred_len, num_nodes)   # [P, N]
        else:
            shape = (num_nodes,)            # [N]
        self.raw_g = nn.Parameter(torch.full(shape, float(gate_bias_init)))

    def forward(self, residual_out: torch.Tensor, s_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            residual_out: [B, P, N] 残差分支预测。
            s_out:        [B, P, N] 周期分支预测。
        Returns:
            y: [B, P, N] 融合预测。
        """
        g = torch.sigmoid(self.raw_g)        # [N] 或 [P, N]，广播到 [B, P, N]
        return s_out + g * residual_out
