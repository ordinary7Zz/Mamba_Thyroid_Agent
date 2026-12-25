import torch
import torch.nn as nn
from basicsr.utils.registry import LOSS_REGISTRY
import torch.nn.functional as F


def gaussian(window_size, sigma):
    gauss = torch.Tensor([torch.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)  # shape: (window_size, 1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)  # (1, 1, window_size, window_size)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()  # (channel, 1, win, win)
    return window


def ssim_map(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    ssim_map_val = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + 1e-8)

    if size_average:
        return ssim_map_val.mean()
    else:
        # 返回每个样本的平均值 (batch size 维度不变)
        return ssim_map_val.view(ssim_map_val.size(0), -1).mean(dim=1)

@LOSS_REGISTRY.register()
class SSIMLoss(nn.Module):
    """SSIM Loss for training with tensor inputs."""

    def __init__(self, window_size=11, size_average=True, loss_weight=1.0):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.loss_weight = loss_weight
        self.channel = 1  # 默认1，遇到不同channel会重新生成窗口
        self.register_buffer('window', create_window(window_size, self.channel))

    def forward(self, pred, target):
        # pred, target: (N, C, H, W)
        channel = pred.size(1)
        if channel != self.channel or self.window.device != pred.device:
            window = create_window(self.window_size, channel).to(pred.device).type_as(pred)
            self.window = window
            self.channel = channel
        else:
            window = self.window

        ssim_val = ssim_map(pred, target, window, self.window_size, channel, self.size_average)
        loss = 1 - ssim_val
        return self.loss_weight * loss
