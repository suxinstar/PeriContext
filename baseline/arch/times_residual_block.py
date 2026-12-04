import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft


class InceptionBlockV1(nn.Module):
    def __init__(self, in_channels, out_channels, num_kernels=4):
        super().__init__()
        self.kernels = nn.ModuleList(
            [nn.Conv2d(in_channels, out_channels, kernel_size=2 * i + 1, padding=i) for i in range(num_kernels)]
        )
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x):
        outputs = [kernel(x) for kernel in self.kernels]
        return torch.stack(outputs, dim=-1).mean(dim=-1)


def fft_for_period(x, top_k=3):
    xf = torch.fft.rfft(x, dim=1)
    frequency_list = xf.abs().mean(dim=0).mean(dim=-1)
    frequency_list[0] = 0
    top_k = min(top_k, max(frequency_list.shape[0] - 1, 1))
    _, top_list = torch.topk(frequency_list, top_k)
    top_list = torch.clamp(top_list, min=1)
    period = torch.div(x.shape[1], top_list, rounding_mode='floor')
    period = torch.clamp(period, min=1)
    period_weight = xf.abs().mean(dim=-1)[:, top_list]
    return period.detach().cpu().tolist(), period_weight


class TimesResidualBlock(nn.Module):
    def __init__(self, seq_len, pred_len, num_nodes, top_k=3, hidden_dim=None, num_kernels=4):
        super().__init__()
        self.seq_len = seq_len
        self.num_nodes = num_nodes
        self.top_k = top_k
        hidden_dim = hidden_dim or num_nodes

        self.conv = nn.Sequential(
            InceptionBlockV1(num_nodes, hidden_dim, num_kernels=num_kernels),
            nn.GELU(),
            InceptionBlockV1(hidden_dim, num_nodes, num_kernels=num_kernels),
        )

    def forward(self, x):
        batch_size, total_steps, num_nodes = x.shape
        periods, period_weight = fft_for_period(x, self.top_k)

        outputs = []
        for period in periods:
            if self.seq_len % period != 0:
                padded_length = ((self.seq_len // period) + 1) * period
                padding = x.new_zeros(batch_size, padded_length - self.seq_len, num_nodes)
                out = torch.cat([x, padding], dim=1)
            else:
                padded_length = self.seq_len
                out = x

            out = out.reshape(batch_size, padded_length // period, period, num_nodes)
            out = out.permute(0, 3, 1, 2).contiguous()
            out = self.conv(out)
            out = out.permute(0, 2, 3, 1).reshape(batch_size, padded_length, num_nodes)
            outputs.append(out[:, :self.seq_len, :])

        outputs = torch.stack(outputs, dim=-1)
        period_weight = F.softmax(period_weight, dim=1).unsqueeze(1).unsqueeze(1)
        period_weight = period_weight.expand(-1, total_steps, num_nodes, -1)
        fused = torch.sum(outputs * period_weight, dim=-1)
        return fused + x
