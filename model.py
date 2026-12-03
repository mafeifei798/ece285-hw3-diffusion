import math

import torch
from torch import nn
import torch.nn.functional as F


class TimeBlock(nn.Module):
    def __init__(self, inputs, outputs, time_dim, dropout=0.):
        super().__init__()
        self.conv1 = nn.Sequential(nn.GroupNorm(8, inputs), nn.SiLU(), nn.Conv2d(inputs, outputs, 3, padding=1))
        self.time = nn.Linear(time_dim, outputs)
        layers = [nn.GroupNorm(8, outputs), nn.SiLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.conv2 = nn.Sequential(*layers, nn.Conv2d(outputs, outputs, 3, padding=1))
        self.skip = nn.Identity() if inputs == outputs else nn.Conv2d(inputs, outputs, 1)

    def forward(self, x, time):
        h = self.conv1(x) + self.time(time)[:, :, None, None]
        return self.skip(x) + self.conv2(h)


class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(8, channels)
        self.qkv = nn.Conv2d(channels, 3 * channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(batch, 3, 4, channels // 4, height * width).unbind(1)
        features = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(features.transpose(-1, -2).reshape_as(x))


class Stage(nn.Module):
    def __init__(self, inputs, channels, time_dim, attention):
        super().__init__()
        self.first = TimeBlock(inputs, channels, time_dim, 0.1)
        self.second = TimeBlock(channels, channels, time_dim, 0.1)
        self.attention = SpatialAttention(channels) if attention else nn.Identity()

    def forward(self, x, time):
        return self.attention(self.second(self.first(x, time), time))


class UNet(nn.Module):
    def __init__(self, width=48, large=False):
        super().__init__()
        channels = [width * m for m in ((1, 2, 4, 6) if large else (1, 2, 3, 4))]
        time_dim = width * 4
        freq = torch.exp(-math.log(10000) * torch.arange(width // 2) / (width // 2 - 1))
        self.register_buffer("freq", freq)
        self.time = nn.Sequential(nn.Linear(width, time_dim), nn.SiLU(), nn.Linear(time_dim, time_dim))
        self.input = nn.Conv2d(3, width, 3, padding=1)
        self.encoder = nn.ModuleList()
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for small, wide in zip(channels, channels[1:]):
            self.encoder.append(Stage(small, small, time_dim, small == channels[2]) if large else TimeBlock(small, small, time_dim))
            self.down.append(nn.Conv2d(small, wide, 4, stride=2, padding=1))
        if large:
            self.middle = nn.ModuleList([Stage(channels[-1], channels[-1], time_dim, attention=True)])
        else:
            self.middle = nn.ModuleList([TimeBlock(channels[-1], channels[-1], time_dim) for _ in range(2)])
        for wide, small in zip(channels[:0:-1], channels[-2::-1]):
            self.up.append(nn.Conv2d(wide, small, 3, padding=1))
            self.decoder.append(Stage(2 * small, small, time_dim, small == channels[2]) if large else TimeBlock(2 * small, small, time_dim))
        self.output = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 3, 3, padding=1))

    def forward(self, x, t):
        angles = t[:, None] * self.freq
        time = self.time(torch.cat((angles.sin(), angles.cos()), dim=1))
        h = self.input(x)
        skips = []
        for block, down in zip(self.encoder, self.down):
            h = block(h, time)
            skips.append(h)
            h = down(h)
        for block in self.middle:
            h = block(h, time)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips)):
            h = up(F.interpolate(h, scale_factor=2, mode="nearest"))
            h = block(torch.cat((h, skip), dim=1), time)
        return self.output(h)


class Diffusion(nn.Module):
    def __init__(self, steps=200):
        super().__init__()
        times = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        curve = torch.cos((times + 0.008) / 1.008 * math.pi / 2).square()
        beta = (1 - curve[1:] / curve[:-1]).clamp(max=0.999)
        alpha = 1 - beta
        cumulative = alpha.cumprod(0)
        prev = torch.cat((torch.ones_like(cumulative[:1]), cumulative[:-1]))
        self.register_buffer("signal", cumulative.sqrt().float())
        self.register_buffer("noise", (1 - cumulative).sqrt().float())
        self.register_buffer("clean_weight", (prev.sqrt() * beta / (1 - cumulative)).float())
        self.register_buffer("noisy_weight", (alpha.sqrt() * (1 - prev) / (1 - cumulative)).float())
        self.register_buffer("std", (beta * (1 - prev) / (1 - cumulative)).sqrt().float())

    def loss(self, model, images, generator=None):
        t = torch.randint(len(self.signal), (len(images),), device=images.device, generator=generator)
        eps = torch.randn(images.shape, device=images.device, generator=generator)
        noisy = self.signal[t, None, None, None] * images + self.noise[t, None, None, None] * eps
        return F.mse_loss(model(noisy, t), eps)

    @torch.inference_mode()
    def sample(self, model, count, size, generator=None):
        device = self.signal.device
        x = torch.randn(count, 3, size, size, device=device, generator=generator)
        for step in reversed(range(len(self.signal))):
            t = torch.full((count,), step, device=device, dtype=torch.long)
            eps = model(x, t)
            clean = ((x - self.noise[step] * eps) / self.signal[step]).clamp(-1, 1)
            x = self.clean_weight[step] * clean + self.noisy_weight[step] * x
            if step:
                x = x + self.std[step] * torch.randn(x.shape, device=device, generator=generator)
        return x


    @torch.inference_mode()
    def ddim(self, model, count, size, num_steps, generator=None, grid="leading"):
        if not 2 <= num_steps <= len(self.signal):
            raise ValueError("DDIM steps must be between 2 and the training schedule length")
        device = self.signal.device
        x = torch.randn(count, 3, size, size, device=device, generator=generator)
        if grid == "leading":
            times = [(i * len(self.signal)) // num_steps for i in reversed(range(num_steps))]
        elif grid == "endpoints":
            times = torch.linspace(len(self.signal) - 1, 0, num_steps).round().long().tolist()
        else:
            raise ValueError(f"Unknown DDIM grid: {grid}")
        for step, previous in zip(times, times[1:] + [-1]):
            t = torch.full((count,), step, device=device, dtype=torch.long)
            eps = model(x, t)
            clean = ((x - self.noise[step] * eps) / self.signal[step]).clamp(-1, 1)
            if previous == -1:
                return clean
            eps = (x - self.signal[step] * clean) / self.noise[step]
            x = self.signal[previous] * clean + self.noise[previous] * eps
