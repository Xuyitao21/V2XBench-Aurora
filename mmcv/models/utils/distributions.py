import torch
import torch.nn as nn

from mmcv.models.builder import LOSSES

from .layers import Bottleneck


class DistributionModule(nn.Module):
    """
    A convolutional net that parametrises a diagonal Gaussian distribution.
    """

    def __init__(
        self, in_channels, latent_dim, min_log_sigma, max_log_sigma):
        super().__init__()
        self.compress_dim = in_channels // 2
        self.latent_dim = latent_dim
        self.min_log_sigma = min_log_sigma
        self.max_log_sigma = max_log_sigma

        # self.encoder = DistributionEncoder2D(
        #     in_channels,
        #     self.compress_dim,
        # )

        self.encoder = DistributionEncoder1DV2(
            in_channels,
            self.compress_dim,
        )

        self.last_conv = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Conv1d(self.compress_dim, out_channels=2 * self.latent_dim, kernel_size=1)
        )

    def forward(self, s_t):
        encoding = self.encoder(s_t.permute(0, 2, 1).float())
        mu_log_sigma = self.last_conv(encoding).permute(0, 2, 1)
        mu = mu_log_sigma[:, :, :self.latent_dim]
        log_sigma = mu_log_sigma[:, :, self.latent_dim:]

        log_sigma = torch.clamp(log_sigma, self.min_log_sigma, self.max_log_sigma)
        return mu, log_sigma

class DistributionEncoder2D(nn.Module):
    """Encodes s_t or (s_t, y_{t+1}, ..., y_{t+H}).
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.model = nn.Sequential(
            Bottleneck(in_channels, out_channels=out_channels, downsample=True),
            Bottleneck(out_channels, out_channels=out_channels, downsample=True),
            Bottleneck(out_channels, out_channels=out_channels, downsample=True),
            Bottleneck(out_channels, out_channels=out_channels, downsample=True),
        )

    def forward(self, s_t):
        return self.model(s_t)

class DistributionEncoder1D(nn.Module):
    """Encodes s_t or (s_t, y_{t+1}, ..., y_{t+H}).
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.model = nn.Sequential(
            nn.Conv1d(in_channels, out_channels=in_channels*2, kernel_size=1, stride=1),
            nn.Conv1d(in_channels*2, out_channels=in_channels*2, kernel_size=1, stride=1),
            nn.Conv1d(in_channels*2, out_channels=in_channels, kernel_size=1, stride=1),
            nn.Conv1d(in_channels, out_channels=out_channels, kernel_size=1, stride=1),
        )

    def forward(self, s_t):
        return self.model(s_t)

class DistributionEncoder1DV2(nn.Module):
    """Encodes s_t or (s_t, y_{t+1}, ..., y_{t+H}).
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels=in_channels * 2, kernel_size=1, stride=1)
        self.conv2 = nn.Conv1d(in_channels * 2, out_channels=in_channels * 2, kernel_size=1, stride=1)
        self.conv3 = nn.Conv1d(in_channels * 2, out_channels=out_channels, kernel_size=1, stride=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, s_t):
        s_t = self.relu(self.conv1(s_t))
        s_t = self.relu(self.conv2(s_t))
        s_t = self.conv3(s_t)

        return s_t

class DistributionDecoder1DV2(nn.Module):
    """Decodes sample to future states.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv1 = nn.Conv1d(in_channels, out_channels=in_channels * 8, kernel_size=1, stride=1)
        self.conv2 = nn.Conv1d(in_channels * 8, out_channels=in_channels * 8, kernel_size=1, stride=1)
        self.conv3 = nn.Conv1d(in_channels * 8, out_channels=out_channels, kernel_size=1, stride=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, f_t):
        f_t = self.relu(self.conv1(f_t))
        f_t = self.relu(self.conv2(f_t))
        f_t = self.conv3(f_t)

        return f_t

class PredictModel(nn.Module):
    """predict future states with rnn.
    """
    def __init__(self, in_channels, out_channels, hidden_channels, num_layers):
        super().__init__()
        self.gru = nn.GRU(input_size=in_channels, hidden_size=hidden_channels, num_layers=num_layers)
        self.linear1 = nn.Linear(hidden_channels, hidden_channels*2)
        self.linear2 = nn.Linear(hidden_channels*2, hidden_channels*4)
        self.linear3 = nn.Linear(hidden_channels*4, out_channels)
        self.relu = nn.ReLU(inplace=True)

    def _gru_forward(self, x, h0):
        """Manual GRU forward pass (batch_first=False, bidirectional=False).

        Some backends lack fused GRU ops; this path uses explicit matmul,
        sigmoid, and tanh steps compatible with checkpoint loading.

        Args:
            x  (Tensor): (seq_len, batch, input_size)
            h0 (Tensor): (num_layers, batch, hidden_size)
        Returns:
            output (Tensor): (seq_len, batch, hidden_size)
            h_n    (Tensor): (num_layers, batch, hidden_size)
        """
        gru = self.gru
        seq_len = x.shape[0]
        num_layers = gru.num_layers
        layer_input = x
        h_n = []
        for layer in range(num_layers):
            w_ih = getattr(gru, f'weight_ih_l{layer}')
            w_hh = getattr(gru, f'weight_hh_l{layer}')
            b_ih = getattr(gru, f'bias_ih_l{layer}', None)
            b_hh = getattr(gru, f'bias_hh_l{layer}', None)
            h_t = h0[layer]
            outputs = []
            for t in range(seq_len):
                gi = torch.matmul(layer_input[t], w_ih.t())
                gh = torch.matmul(h_t, w_hh.t())
                if b_ih is not None:
                    gi = gi + b_ih
                if b_hh is not None:
                    gh = gh + b_hh
                i_r, i_z, i_n = gi.chunk(3, dim=1)
                h_r, h_z, h_n_ = gh.chunk(3, dim=1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n_)
                h_t = (1 - z) * n + z * h_t
                outputs.append(h_t)
            layer_input = torch.stack(outputs, dim=0)
            h_n.append(h_t)
        return layer_input, torch.stack(h_n, dim=0)

    def forward(self, x , h):
        x, h = self._gru_forward(x, h)
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        x = self.linear3(x)
        return x

@LOSSES.register_module()
class ProbabilisticLoss(nn.Module):
    def __init__(self,
                 loss_weight=1.0,
                 min_loss_weight=None,
                 anneal_start_iter=0,
                 anneal_end_iter=0,
                 anneal_schedule=None,
                 max_kl_per_dim=None):
        super().__init__()
        self.loss_weight = float(loss_weight)
        self.min_loss_weight = float(
            self.loss_weight if min_loss_weight is None else min_loss_weight)
        self.anneal_start_iter = int(anneal_start_iter)
        self.anneal_end_iter = int(anneal_end_iter)
        self.anneal_schedule = None
        if anneal_schedule is not None:
            self.anneal_schedule = [
                (int(step), float(weight)) for step, weight in anneal_schedule]
            self.anneal_schedule.sort(key=lambda x: x[0])
        self.max_kl_per_dim = None if max_kl_per_dim is None else float(max_kl_per_dim)
        self.register_buffer(
            '_anneal_iter',
            torch.zeros((), dtype=torch.long),
            persistent=True)

    def _current_loss_weight(self, device, dtype):
        if self.anneal_schedule:
            cur_iter = int(self._anneal_iter.item())
            if cur_iter <= self.anneal_schedule[0][0]:
                weight = self.anneal_schedule[0][1]
            elif cur_iter >= self.anneal_schedule[-1][0]:
                weight = self.anneal_schedule[-1][1]
            else:
                weight = self.anneal_schedule[-1][1]
                for (start_iter, start_weight), (end_iter, end_weight) in zip(
                        self.anneal_schedule[:-1], self.anneal_schedule[1:]):
                    if start_iter <= cur_iter <= end_iter:
                        progress = (cur_iter - start_iter) / float(end_iter - start_iter)
                        weight = start_weight + (end_weight - start_weight) * progress
                        break
            return torch.tensor(weight, device=device, dtype=dtype)

        if self.anneal_end_iter <= self.anneal_start_iter:
            return torch.tensor(self.loss_weight, device=device, dtype=dtype)

        cur_iter = self._anneal_iter.to(device=device, dtype=dtype)
        progress = (cur_iter - float(self.anneal_start_iter)) / float(
            self.anneal_end_iter - self.anneal_start_iter)
        progress = progress.clamp(min=0.0, max=1.0)
        return self.min_loss_weight + (
            self.loss_weight - self.min_loss_weight) * progress

    def forward(self, output, valid_mask):
        present_mu = output['present_mu'].float()
        present_log_sigma = output['present_log_sigma'].float()
        future_mu = output['future_mu'].float()
        future_log_sigma = output['future_log_sigma'].float()
        loss_weight = self._current_loss_weight(future_mu.device, future_mu.dtype)
        if self.training:
            self._anneal_iter += 1

        var_future = torch.exp((2 * future_log_sigma).clamp(min=-10.0, max=10.0))
        var_present = torch.exp((2 * present_log_sigma).clamp(min=-10.0, max=10.0))
        kl_div = (
                present_log_sigma - future_log_sigma - 0.5 + (var_future + (future_mu - present_mu) ** 2) / (
                    2 * var_present)
        )
        kl_div = torch.nan_to_num(
            kl_div, nan=0.0, posinf=1e4, neginf=0.0).clamp(min=0.0)
        if self.max_kl_per_dim is not None:
            kl_div = kl_div.clamp(max=self.max_kl_per_dim)
        kl_div = kl_div * valid_mask.any(dim=-1).unsqueeze(-1).unsqueeze(-1)
        kl_loss = torch.mean(torch.sum(kl_div, dim=-1)) * loss_weight

        return kl_loss


