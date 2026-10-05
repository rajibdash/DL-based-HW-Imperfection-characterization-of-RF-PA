# 1. Test data and testbed requirements for PA imperfections

## Sources of realistic data
| Option | Description |
|---|---|
| Bench testbed | Vector signal generator (VSG) -> driver -> DUT PA -> attenuator -> vector signal analyser (VSA) / scope. Capture baseband IQ of input `x` and output `y`. Typical signals: 5G NR / LTE / OFDM, 20-100 MHz, PAPR-clipped, several power levels. |
| SDR testbed | USRP/ADALM-Pluto TX -> PA -> RX loop-back, same IQ capture. |
| Public datasets | e.g. the DPD open datasets released with the *DPD challenge / OpenDPD* works (APA / DPA PAs, 200 MHz OFDM). Convert to `.npz` (`x`,`y`) and load with `rfpa.signals.load_testbed_capture`. |
| Simulation (this repo) | `rfpa.pa.wiener_hammerstein_pa` = memory filter -> Saleh AM/AM-AM/PM -> output filter. |

## Capture checklist
1. Use a well band-limited excitation (otherwise ACPR floor is the source, not the PA); see `rfpa.signals.ofdm_signal`.
2. Sweep average power (back-off) so compression and AM/PM are excited; record several captures.
3. Sample at >= 3-5x signal bandwidth to see 3rd/5th-order spectral regrowth.
4. Time-align (`signals.align`) and normalise complex gain; verify with cross-correlation peak.
5. Keep receiver SNR well above the PA distortion level (>= 10 dB margin) and avoid ADC clipping.
6. Separate train / validation / test captures (different seeds/realisations).

## Testbed-like emulation
`signals.emulate_testbed_capture` degrades clean simulated data with fractional delay mismatch,
receiver noise (45 dB SNR) and 12-bit ADC quantisation so models can be validated against
measurement artefacts before real data is available. To use real data:
```python
from rfpa.signals import load_testbed_capture
x, y = load_testbed_capture("data/my_capture.npz")   # or CSV: xI,xQ,yI,yQ
```
