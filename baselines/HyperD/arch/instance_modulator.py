"""
Instance-Adaptive Periodic Modulation (IAM) for HyperD
=======================================================
HyperD 的周期分支（daily_emb / weekly_emb）只用**时间索引**查一张可学习的静态
模板表，完全不看当前输入窗口 x。这意味着周期分量是一份"静态平均模板"：

  * 对"今天是否异常"毫无感知 —— 若今天因事故/天气整体偏低 20%，模板照样
    吐出正常日曲线，偏差只能全甩给残差分支去硬扛；
  * 同一时刻所有 batch 样本拿到完全相同的周期值，没有任何实例自适应能力。

这是一个**真实的信息缺失**（不是和 STFE 的重复）：周期分量在输出端是"死"的。

IAM 在周期输出端引入一个轻量的 **FiLM 风格实例调制**：

    S_out' = S_out * (1 + scale) + shift

其中 (scale, shift) 是 **per-sample、per-node** 的调制系数，由当前实例的
**去周期残差** ``residual_in = x - S_in`` 沿时间维编码生成。residual_in 直接
反映"当前窗口偏离正常周期模板多少"，是最干净的实例状态信号。

直觉：
  * 今天整体偏低 → residual_in 偏负 → 学出 shift<0 / scale<0，把未来周期
    分量整体压低，让 S_out 贴合当前实例水平；
  * 今天正常 → residual_in≈0 → scale≈shift≈0，退化为原静态模板。

**零初始化保护（关键）**：
  to_scale / to_shift 末层权重与偏置全置零 → 训练初始 scale=shift=0，
  S_out' ≡ S_out，精确退化为已验证的静态模板 baseline，只在训练中"按需偏离"。

**极轻量**：仅 seq_len*hidden + hidden*2*2 参数（PEMS04 约 500 个），
远小于 PR-Gate 的 8.7 万，规避过拟合风险。

形状：context [B, L, N]（residual_in），s_out [B, P, N] → 返回 [B, P, N]。
"""

import torch
import torch.nn as nn


class InstancePeriodicModulator(nn.Module):
    """周期分支的实例自适应 FiLM 调制头。

    Args:
        seq_len:    历史窗口长度 L（context 的时间维）。
        num_nodes:  节点数 N。
        hidden:     时间编码器隐藏宽度（per-node 共享）。
        per_horizon: 若 True，scale/shift 为 [B,P,N]（每个预测步独立，由一个
                     额外的 horizon 头生成）；否则为 [B,1,N] 广播到所有步。
                     默认 False —— 更省参、更稳，对"今天整体偏移"这类实例
                     异常已足够。
    """

    def __init__(
        self,
        seq_len: int,
        num_nodes: int,
        hidden: int = 32,
        per_horizon: bool = False,
        pred_len: int = 12,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.num_nodes = num_nodes
        self.per_horizon = bool(per_horizon)
        self.pred_len = pred_len

        # 沿时间维 L 编码，per-node 共享（作用在最后一维 L 上）。
        self.encoder = nn.Sequential(
            nn.Linear(seq_len, hidden),
            nn.GELU(),
        )
        out_dim = pred_len if self.per_horizon else 1
        self.to_scale = nn.Linear(hidden, out_dim)
        self.to_shift = nn.Linear(hidden, out_dim)

        self._zero_init()

    def _zero_init(self) -> None:
        """零初始化，使调制初始为恒等：scale=0, shift=0 → S_out 不变。"""
        nn.init.zeros_(self.to_scale.weight)
        nn.init.zeros_(self.to_scale.bias)
        nn.init.zeros_(self.to_shift.weight)
        nn.init.zeros_(self.to_shift.bias)
        # 编码器小初始化，避免初期梯度过大
        nn.init.xavier_uniform_(self.encoder[0].weight, gain=0.1)
        nn.init.zeros_(self.encoder[0].bias)

    def forward(self, context: torch.Tensor, s_out: torch.Tensor) -> torch.Tensor:
        """
        Args:
            context: [B, L, N] 实例状态信号（residual_in = x - S_in）。
            s_out:   [B, P, N] 周期分支输出。
        Returns:
            [B, P, N] 调制后的周期输出。
        """
        h = context.transpose(1, 2)            # [B, N, L]
        h = self.encoder(h)                    # [B, N, hidden]
        if self.per_horizon:
            scale = self.to_scale(h).permute(0, 2, 1)   # [B, P, N]
            shift = self.to_shift(h).permute(0, 2, 1)   # [B, P, N]
        else:
            scale = self.to_scale(h).transpose(1, 2)    # [B, 1, N]
            shift = self.to_shift(h).transpose(1, 2)    # [B, 1, N]
        return s_out * (1.0 + scale) + shift
