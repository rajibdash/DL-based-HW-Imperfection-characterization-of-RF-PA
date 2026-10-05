"""Compare models on ideal (linear) PA vs. imperfect PA, simulated and testbed-like data.
Usage: python scripts/run_comparison.py [--fast]
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rfpa import metrics
from rfpa.experiment import make_data, default_models, evaluate

fast = "--fast" in sys.argv
out = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(out, exist_ok=True)
lines = []


def table(title, rows):
    lines.append(f"\n### {title}\n")
    lines.append("| Model | NMSE (dB) | ACPR (dBc) | EVM (%) | Real params | Real MACs/sample | Fit time (s) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['model']} | {r['nmse']:.1f} | {r['acpr']:.1f} | {r['evm']:.2f} | "
                     f"{r['params']} | {r['macs']} | {r['fit_s']:.1f} |")


for tb in (False, True):
    x, y = make_data(6.0, testbed=tb)
    tag = "testbed-like capture" if tb else "clean simulation"
    table(f"Imperfect PA, 6 dB IBO, {tag}", evaluate(default_models(fast), x, y))

# imperfection vs. perfection: PA output without any model vs. ideal linear amplification
x, y = make_data(6.0)
g = np.vdot(x, y) / np.vdot(x, x)
lines.append("\n### Perfect (linear) vs. imperfect PA, no linearisation, 6 dB IBO\n")
lines.append("| Case | ACPR (dBc) | EVM (%) |\n|---|---|---|")
lines.append(f"| Ideal linear PA | {metrics.acpr_db(x):.1f} | 0.00 |")
lines.append(f"| Imperfect PA | {metrics.acpr_db(y):.1f} | {metrics.evm_percent(x, y):.2f} |")

# back-off sweep
ibos = [3, 5, 7, 9, 12]
names, res = None, {}
for ibo in ibos:
    x, y = make_data(ibo, n=20000)
    for r in evaluate(default_models(fast), x, y):
        res.setdefault(r["model"], []).append(r["nmse"])
lines.append("\n### NMSE (dB) vs. input back-off\n")
lines.append("| Model | " + " | ".join(f"{i} dB" for i in ibos) + " |")
lines.append("|---|" + "---|" * len(ibos))
for k, v in res.items():
    lines.append(f"| {k} | " + " | ".join(f"{a:.1f}" for a in v) + " |")
plt.figure()
for k, v in res.items():
    plt.plot(ibos, v, marker="o", label=k)
plt.xlabel("Input back-off (dB)"); plt.ylabel("NMSE (dB)"); plt.grid(); plt.legend()
plt.savefig(os.path.join(out, "nmse_vs_backoff.png"), dpi=120)

# AM/AM, AM/PM + spectrum
x, y = make_data(3.0)
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].plot(np.abs(x[:5000]), np.abs(y[:5000]), ".", ms=1); ax[0].set_title("AM/AM")
ax[1].plot(np.abs(x[:5000]), np.degrees(np.angle(y[:5000] * np.conj(x[:5000]))), ".", ms=1); ax[1].set_title("AM/PM (deg)")
for s, l in ((x, "input"), (y, "PA output")):
    f = np.fft.fftshift(np.fft.fftfreq(1024)); p = np.fft.fftshift(np.abs(np.fft.fft(s[:len(s)//1024*1024].reshape(-1, 1024), axis=1)).mean(0))
    ax[2].plot(f, 20 * np.log10(p / p.max()), label=l)
ax[2].legend(); ax[2].set_title("Spectrum (spectral regrowth)")
plt.tight_layout(); plt.savefig(os.path.join(out, "pa_characteristics.png"), dpi=120)

with open(os.path.join(out, "results.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
