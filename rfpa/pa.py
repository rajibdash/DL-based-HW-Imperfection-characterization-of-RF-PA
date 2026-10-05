"""Behavioural PA ground-truth models (the 'imperfection')."""
import numpy as np
from scipy.signal import lfilter


def rapp(x, gain=1.0, vsat=1.0, p=2.0):
    """Rapp solid-state PA: AM/AM compression, no AM/PM."""
    a = np.abs(x)
    return gain * x / (1 + (gain * a / vsat) ** (2 * p)) ** (1 / (2 * p))


def saleh(x, aa=2.1587, ba=1.1517, ap=4.0033, bp=9.1040):
    """Saleh TWT-style model: AM/AM and AM/PM."""
    r2 = np.abs(x) ** 2
    return aa * x / (1 + ba * r2) * np.exp(1j * ap * r2 / (1 + bp * r2))


def wiener_hammerstein_pa(x, memory_b=(1.0, 0.25, -0.08), memory_a=(1.0, -0.2),
                          nl="saleh", out_b=(1.0, 0.12)):
    """Memory PA: input FIR/IIR filter -> static nonlinearity -> output FIR.
    Produces frequency-dependent distortion (memory effects) as seen on real PAs.
    """
    u = lfilter(memory_b, memory_a, x)
    u = u / 1.0
    v = saleh(u * 0.6, aa=1.6, ba=0.9) if nl == "saleh" else rapp(u, p=1.5)
    return lfilter(out_b, [1.0], v)
