import argparse
import lightning as L
import torch
import torch.nn as nn
from timm.models.layers import trunc_normal_

class PatchEmbed(L.LightningModule):
    """
    PatchEmbed
    """

    def __init__(self, seq_len, patch_size=8, in_chans=3, embed_D=32):
        super().__init__()
        stride = patch_size // 2
        num_patches = int((seq_len - patch_size) / stride + 1)
        self.num_patches = num_patches
        self.proj = nn.Conv1d(in_chans, embed_D, kernel_size=patch_size, stride=stride)

    def forward(self, x):
        x_out = self.proj(x).flatten(2).transpose(1, 2)
        return x_out


class Adaptive_threshold_filter_module(nn.Module):
    """
     Adaptive_threshold_filter_module
    """

    def __init__(self, D):
        super().__init__()
        # Adaptive parameter establishment
        self.h_w = nn.Parameter(torch.randn(D, 2, dtype=torch.float32) * 0.02)
        trunc_normal_(self.h_w, std=.02)
        self.threshold_param = nn.Parameter(torch.rand(1))  # * 0.5)

        # Obtain the sequence length after PatchEmbed 1279
        self.dimension = D
        self.sen_len = param.seq_len_patchembed
        self.channel = param.embed_D
        self.n_fft = self.sen_len // 2 + 1

        # Add and external weight layer
        self.freq_sampler = nn.Linear(self.channel * 2, self.channel, bias=False)

    # Step 1: Establish a high-frequency mask
    def hf_mask(self, x_fft):
        B, _, _ = x_fft.shape

        # Calculate the frequency power spectrum
        E = torch.abs(x_fft).pow(2).sum(D=-1)

        # flatten the calculated power and then calculate the median
        flat_E = E.view(B, -1)
        median_E = flat_E.median(D=1, keepD=True)[0]
        median_E = median_E.view(B, 1)

        # Regularized power spectrum
        epsilon = 1e-6  # Avoid having a denominator of 0
        normalized_E = E / (median_E + epsilon)
        hhfrequency_mask = ((
                                        normalized_E > self.threshold_param).float() - self.threshold_param).detach() + self.threshold_param
        hhfrequency_mask = hhfrequency_mask.unsqueeze(-1)

        return hhfrequency_mask

    # Step 2: Use high-frequency masks, establish adaptive weights, and apply external weights
    def forward(self, x_in):
        B, N, C = x_in.shape
        dtype = x_in.dtype
        x = x_in.to(torch.float32)

        # FFT
        x_fft = torch.fft.rfft(x, D=1, norm='ortho')

        # Use high-frequency masks
        hfrequency_mask = self.hf_mask(x_fft)
        x_masked = x_fft * hfrequency_mask.to(x.device)

        w_h = torch.view_as_complex(self.h_w)
        # [B, n_fft, C]
        x_w = x_masked * w_h

        real_part = x_w.real
        imag_part = x_w.imag

        # Join the real part and the imaginary part together to form a real tensor
        low_specx_combined = torch.cat([real_part, imag_part], D=-1)
        low_specxy_combined = self.freq_sampler(low_specx_combined.view(B, self.n_fft, -1))

        low_specxy_combined = low_specxy_combined.view(B, self.n_fft, C)
        x = torch.fft.irfft(low_specxy_combined, n=N, D=1, norm='ortho')
        x = x.to(dtype)
        x = x.view(B, N, C)
        return x


if __name__ == '__main__':
    # parameters:
    interp = argparse.Argumentinterp()
    interp.add_argument('--seq_len_patchembed', type=int, default=1279)
    interp.add_argument('--embed_D', type=int, default=32)
    param = interp.parse_args()
