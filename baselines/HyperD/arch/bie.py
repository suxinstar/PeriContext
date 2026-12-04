"""
Cross-Scale Bilateral Periodic Exchange (BIE) for HyperD
=========================================================
将 BMCNet 的 BIE 适配到 HyperD 的时序特征 (B, L, N)。

维度映射：
  图像 BIE  (B, C, H, W)  ←→  时序 BIE (B, L, N)
  C (通道)                ←→  N  (节点)
  H×W (空间位置)          ←→  L  (时间步)

核心注意力：
  cluster_d / cluster_w: (B, N, L)  — 以 x_int 为背景生成的共享类中心
  k_d / k_w:             (B, N, L)  — value 投影
  att:  [B, N, L] × [B, L, N] → [B, N, N]  (节点/通道间跨周期关联矩阵)
  out:  [B, N, N] × [B, N, L] → [B, N, L] → (B, L, N)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualLinear(nn.Module):
    """Linear-ReLU-Linear 残差块，作用于最后一个维度 N。"""

    def __init__(self, nf: int):
        super().__init__()
        self.fc1 = nn.Linear(nf, nf)
        self.fc2 = nn.Linear(nf, nf)
        # kaiming 初始化后缩小权重，对应 BMCNet 的 initialize_weights(..., 0.1)
        for fc in (self.fc1, self.fc2):
            nn.init.kaiming_normal_(fc.weight, a=0, mode='fan_in')
            fc.weight.data *= 0.1
            nn.init.zeros_(fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.fc2(F.relu(self.fc1(x), inplace=True))


class CrossScaleBIE(nn.Module):
    """
    Cross-Scale Bilateral Periodic Exchange。

    将日周期特征 S_D 和周周期特征 S_W 视为两个平行事件流，
    通过在节点（通道）维度计算日←周、周←日的互注意力矩阵，
    实现全局周期结构的跨尺度互补，同时用门控机制屏蔽单节点噪声。

    参数
    ----
    num_nodes : int    节点数 N，即 HyperD 中 num_nodes
    dropout   : float  注意力 dropout 概率

    输入 / 输出
    -----------
    x_d, x_w, x_int : (B, L, N)  日周期、周周期、中间全局状态
    返回             : Y_d, Y_w, Y_int，形状均为 (B, L, N)
    """

    def __init__(self, num_nodes: int, dropout: float = 0.1):
        super().__init__()
        nf = num_nodes
        self.scale = nf ** -0.5

        # ① 残差自处理（对应 BMCNet BIE 中的 conv1 / conv2）
        self.res_d = ResidualLinear(nf)
        self.res_w = ResidualLinear(nf)

        # ② concat-project: [x_int; x_d/w] (B, L, 2N) → (B, L, N)
        #    对应 convf1 / convf2
        self.convf_d = nn.Linear(2 * nf, nf, bias=False)
        self.convf_w = nn.Linear(2 * nf, nf, bias=False)
        self.norm_s  = nn.LayerNorm(nf)

        # ③ clustering：将合并后的嵌入映射到共享类中心空间
        self.clustering = nn.Linear(nf, nf, bias=False)

        # ④ value 投影（对应 v1 / v2）
        self.v_d = nn.Linear(nf, nf, bias=False)
        self.v_w = nn.Linear(nf, nf, bias=False)

        # ⑤ 门控融合（对应 gated1 / gated2）
        self.gate_d = nn.Sequential(nn.Linear(nf, nf), nn.Sigmoid())
        self.gate_w = nn.Sequential(nn.Linear(nf, nf), nn.Sigmoid())

        # ⑥ 中间状态更新：[x_xd; x_xw] → x_int（对应 unclustering）
        self.unclustering = nn.Linear(2 * nf, nf, bias=False)

        self.dropout = nn.Dropout(dropout)

        # 初始化
        for m in (self.convf_d, self.convf_w, self.clustering,
                  self.unclustering, self.v_d, self.v_w):
            nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
            m.weight.data *= 0.1

    def forward(
        self,
        x_d:   torch.Tensor,   # (B, L, N)  日周期特征
        x_w:   torch.Tensor,   # (B, L, N)  周周期特征
        x_int: torch.Tensor,   # (B, L, N)  中间全局状态（初始 = (x_d+x_w)/2）
    ):
        B, L, N = x_d.shape

        # ① 残差自处理
        x_d_ = self.res_d(x_d)    # (B, L, N)
        x_w_ = self.res_w(x_w)    # (B, L, N)

        # ② 生成共享类中心：以 x_int 为全局背景，提取各周期的类中心
        #    [x_int; x_d] → Linear → LayerNorm → clustering → (B, L, N)
        x_xd = self.clustering(
            self.norm_s(self.convf_d(torch.cat([x_int, x_d], dim=-1)))
        )   # (B, L, N)
        x_xw = self.clustering(
            self.norm_s(self.convf_w(torch.cat([x_int, x_w], dim=-1)))
        )   # (B, L, N)

        # ③ 转置到 (B, N, L)，在节点（通道）维度计算跨周期关联
        x_xd_t = x_xd.permute(0, 2, 1)                    # (B, N, L)
        x_xw_t = x_xw.permute(0, 2, 1)                    # (B, N, L)

        k_d = self.v_d(x_d).permute(0, 2, 1)              # (B, N, L)
        k_w = self.v_w(x_w).permute(0, 2, 1)              # (B, N, L)

        # ④ 跨周期注意力：[B, N, L] × [B, L, N] → [B, N, N]
        att_dw = torch.bmm(x_xd_t, k_w.permute(0, 2, 1)) * self.scale   # 日查询周
        att_wd = torch.bmm(x_xw_t, k_d.permute(0, 2, 1)) * self.scale   # 周查询日

        # ⑤ 加权聚合：[B, N, N] × [B, N, L] → [B, N, L] → (B, L, N)
        z_dw = self.dropout(
            torch.bmm(torch.softmax(att_dw, dim=-1), k_w)
        ).permute(0, 2, 1)   # (B, L, N)  日←周 跨尺度信息
        z_wd = self.dropout(
            torch.bmm(torch.softmax(att_wd, dim=-1), k_d)
        ).permute(0, 2, 1)   # (B, L, N)  周←日 跨尺度信息

        # ⑥ 门控融合：平衡交换信息与自身残差，屏蔽单节点随机噪声
        W_d  = self.gate_d(z_dw + x_d_)
        Y_d  = W_d  * z_dw + (1.0 - W_d)  * x_d_          # (B, L, N)

        W_w  = self.gate_w(z_wd + x_w_)
        Y_w  = W_w  * z_wd + (1.0 - W_w)  * x_w_          # (B, L, N)

        # ⑦ 更新中间全局状态
        Y_int = self.unclustering(
            torch.cat([x_xd, x_xw], dim=-1)
        ) + x_int                                            # (B, L, N)

        return Y_d, Y_w, Y_int
