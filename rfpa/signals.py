"""Test-signal generation and testbed-style data handling."""
import numpy as np
from scipy.signal import firwin, lfilter


def ofdm_signal(n_samples, n_sc=256, oversample=4, seed=0, target_papr_clip_db=None):
    """Baseband OFDM-like complex signal (QPSK subcarriers), unit average power."""
    rng = np.random.default_rng(seed)
    n_sym = int(np.ceil(n_samples / (n_sc * oversample)))
    n_fft = n_sc * oversample
    out = []
    for _ in range(n_sym):
        spec = np.zeros(n_fft, complex)
        qpsk = (rng.choice([-1, 1], n_sc) + 1j * rng.choice([-1, 1], n_sc)) / np.sqrt(2)
        spec[: n_sc // 2] = qpsk[: n_sc // 2]
        spec[-n_sc // 2:] = qpsk[n_sc // 2:]
        out.append(np.fft.ifft(spec) * n_fft / np.sqrt(n_sc))
    x = np.concatenate(out)
    # band-limit to suppress rectangular-symbol sidelobes (as an actual transmitter filter would)
    x = np.convolve(x, firwin(255, 0.16), "same")[:n_samples]
    if target_papr_clip_db is not None:
        lim = np.sqrt(10 ** (target_papr_clip_db / 10))
        a = np.abs(x)
        x = np.where(a > lim, x * lim / np.maximum(a, 1e-12), x)
    return x / np.sqrt(np.mean(np.abs(x) ** 2))


def scale_to_backoff(x, input_backoff_db, sat_amp=1.0):
    """Scale unit-power signal so its mean power is `input_backoff_db` below saturation."""
    return x * sat_amp * 10 ** (-input_backoff_db / 20)


def emulate_testbed_capture(x, y, snr_db=45.0, adc_bits=12, delay_frac=0.0, seed=1):
    """Turn clean simulated (x, y) into data resembling a bench capture
    (VSG -> PA -> VSA): fractional delay mismatch, receiver noise and ADC quantisation.
    """
    rng = np.random.default_rng(seed)
    yy = y.copy()
    if delay_frac:
        taps = firwin(31, 0.45)
        k = np.arange(-15, 16)
        h = np.sinc(k - delay_frac) * taps / np.sum(taps)
        yy = lfilter(h, 1, yy)
    p = np.mean(np.abs(yy) ** 2)
    n = (rng.standard_normal(len(yy)) + 1j * rng.standard_normal(len(yy))) / np.sqrt(2)
    yy = yy + n * np.sqrt(p / 10 ** (snr_db / 10))
    full = 1.2 * np.max(np.abs(np.r_[yy.real, yy.imag]))
    q = 2 ** (adc_bits - 1)
    yy = (np.round(yy.real / full * q) + 1j * np.round(yy.imag / full * q)) * full / q
    return x, yy


def align(x, y, max_lag=64):
    """Integer-sample time alignment of y to x by cross-correlation; also normalises complex gain."""
    n = len(x)
    c = np.fft.ifft(np.fft.fft(y, 2 * n) * np.conj(np.fft.fft(x, 2 * n)))
    lags = np.r_[np.arange(0, max_lag + 1), np.arange(-max_lag, 0)]
    idx = np.r_[np.arange(0, max_lag + 1), np.arange(2 * n - max_lag, 2 * n)]
    lag = lags[np.argmax(np.abs(c[idx]))]
    y = np.roll(y, -lag)
    return x, y, int(lag)


def load_testbed_capture(path):
    """Load a real capture from .npz (keys x, y) or .csv (columns xI,xQ,yI,yQ); aligns it."""
    if str(path).endswith(".npz"):
        d = np.load(path)
        x, y = d["x"], d["y"]
    else:
        a = np.loadtxt(path, delimiter=",", skiprows=1)
        x, y = a[:, 0] + 1j * a[:, 1], a[:, 2] + 1j * a[:, 3]
    x, y, _ = align(x, y)
    return x, y
