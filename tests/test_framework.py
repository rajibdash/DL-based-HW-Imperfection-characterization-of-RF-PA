import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rfpa import signals, pa, metrics
from rfpa.models import MemoryPolynomial, RVTDNN
from rfpa.experiment import make_data


def test_signal_power_and_backoff():
    x = signals.ofdm_signal(8192)
    assert abs(np.mean(abs(x) ** 2) - 1) < 1e-6
    assert abs(10 * np.log10(np.mean(abs(signals.scale_to_backoff(x, 6)) ** 2)) + 6) < 1e-6


def test_pa_compresses():
    a = np.array([0.1, 2.0])
    y = np.abs(pa.rapp(a))
    assert y[1] < 2.0 * 0.6 and abs(y[0] - 0.1) < 1e-3


def test_align_recovers_delay():
    x = signals.ofdm_signal(4096)
    _, _, lag = signals.align(x, np.roll(x, 5))
    assert lag == 5


def test_mp_fits_exact_mp_system():
    x = signals.ofdm_signal(4000) * 0.5
    m = MemoryPolynomial(5, 2)
    m.w = np.array([1, 0.1j, 0.05, 0.02, -0.1, 0.01], complex)
    y = m.predict(x)
    f = MemoryPolynomial(5, 2).fit(x, y)
    assert metrics.nmse_db(y, f.predict(x)) < -100


def test_memory_and_nn_beat_memoryless():
    x, y = make_data(6.0, n=8000)
    n = 4000
    res = {}
    for m in (MemoryPolynomial(7, 1), MemoryPolynomial(7, 3), RVTDNN(epochs=40)):
        res[m.name] = metrics.nmse_db(y[n:], m.fit(x[:n], y[:n]).predict(x[n:]))
    vals = list(res.values())
    assert vals[1] < vals[0] - 5 and vals[2] < 0
