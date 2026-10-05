"""Performance metrics."""
import numpy as np
from scipy.signal import welch


def nmse_db(y, y_hat):
    return 10 * np.log10(np.sum(np.abs(y - y_hat) ** 2) / np.sum(np.abs(y) ** 2))


def evm_percent(ref, y):
    """EVM after best complex-gain normalisation."""
    g = np.vdot(y, ref) / np.vdot(y, y)
    return 100 * np.sqrt(np.sum(np.abs(ref - g * y) ** 2) / np.sum(np.abs(ref) ** 2))


def acpr_db(y, bw=0.25, guard=0.0):
    """Adjacent-channel power ratio (worst side) for a signal occupying +-bw/2 of normalised fs=1."""
    f, p = welch(y, fs=1.0, nperseg=1024, return_onesided=False)
    f = np.fft.fftshift(f)
    p = np.fft.fftshift(p)
    main = p[np.abs(f) <= bw / 2].sum()
    lo = p[(f >= -1.5 * bw - guard) & (f < -bw / 2 - guard)].sum()
    hi = p[(f > bw / 2 + guard) & (f <= 1.5 * bw + guard)].sum()
    return 10 * np.log10(max(lo, hi) / main)
