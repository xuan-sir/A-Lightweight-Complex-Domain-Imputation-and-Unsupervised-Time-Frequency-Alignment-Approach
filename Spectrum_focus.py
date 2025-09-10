import torch.fft
import numpy as np


class SpectrumFocusing:
    """
    Spectrum Focusing
    The main process of Spectrum Focusing
    """

    def __init__(self, M, L):
        """
        Parameters：
        M: Number of sub-channels (Interval)
        L: Multiples of zeros
        """
        self.M = M
        self.L = L

    def Spectrum_focusing(self, x):
        """
        Parameters：
        x: input

        return:
        Results of Spectrum Focusing
        """

        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()

        x = x.transpose(1, 2)
        B, C, N = x.shape

        # Step 1: Draw values at intervals of M bits and divide them into M sub-channels
        subchannels = []
        for m in range(self.M):
            # Subchannel
            subchannel = x[:, :, m::self.M]
            subchannels.append(subchannel)

        # Step 2: Perform an L-fold zero-supplemented Fourier transform on each sub-channel
        spectra = []
        for m, subchannel in enumerate(subchannels):
            sub_len = subchannel.shape[2]

            # Zeroing - Create a zero tensor of the appropriate shape
            padded = torch.zeros(B, C, sub_len * self.L, dtype=subchannel.dtype)
            padded[:, :, :sub_len] = subchannel

            # RFFT
            spectrum = torch.fft.rfft(padded, dim=2)
            spectra.append(spectrum)

        # Step 3: After compensating for the phase difference of each sub-channel's spectrum, superimpose them
        spectrum_len = spectra[0].shape[2]
        focused_spectrum = torch.zeros_like(spectra[0])

        # Create the frequency index k
        k = torch.arange(spectrum_len, dtype=torch.float32)

        for m, spectrum in enumerate(spectra):
            # Calculate the phase compensation factor
            # Each sub-channel has a delay of m sampling points relative to the original signal
            # The compensation factor is exp(-2j * π * m * k/(N * self.L)).
            phase_compensation = torch.exp(-2j * torch.pi * m * k / (N * self.L))

            # Ensure that the phase compensation factor matches the spectral shape
            phase_compensation = phase_compensation.view(B, C, -1)

            # Apply phase compensation and superposition
            focused_spectrum += spectrum * phase_compensation

        return focused_spectrum