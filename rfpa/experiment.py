"""Shared experiment helpers."""
import time
import numpy as np
from . import signals, pa, metrics
from .models import MemoryPolynomial, RVTDNN


def make_data(backoff_db=6.0, n=40000, testbed=False, seed=0):
    x = signals.ofdm_signal(n, seed=seed)
    x = signals.scale_to_backoff(x, backoff_db, sat_amp=1.0)
    y = pa.wiener_hammerstein_pa(x)
    if testbed:
        x, y = signals.emulate_testbed_capture(x, y)
        x, y, _ = signals.align(x, y)
    return x, y


def default_models(fast=False):
    return [
        MemoryPolynomial(order=7, memory=1),
        MemoryPolynomial(order=7, memory=3),
        MemoryPolynomial(order=9, memory=5),
        RVTDNN(memory=4, hidden=(16, 16), epochs=30 if fast else 150),
    ]


def evaluate(models, x, y, split=0.5):
    n = int(len(x) * split)
    rows = []
    for m in models:
        t0 = time.time()
        m.fit(x[:n], y[:n])
        tfit = time.time() - t0
        yh = m.predict(x[n:])
        rows.append(dict(model=m.name, nmse=metrics.nmse_db(y[n:], yh),
                         acpr=metrics.acpr_db(yh), evm=metrics.evm_percent(y[n:], yh),
                         params=m.n_params(), macs=m.macs_per_sample(), fit_s=tfit))
    return rows
