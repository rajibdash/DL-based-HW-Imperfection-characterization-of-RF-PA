# Deep Learning-Based Hardware Imperfection Characterization for RF Power Amplifiers

Canonical technical guide for this repository. Read it top to bottom for the
concepts, or jump to [§8](#8-implemented-vs-specified-vs-remaining-work) and
[§9](#9-actions-to-be-taken) if you want to contribute.

## Executive summary

An RF power amplifier (PA) is most power-efficient when driven close to
saturation, and that is exactly where it distorts the signal most. This project
learns the *behaviour* of a PA from complex-baseband input/output captures
(`x[n]` in, `y[n]` out) so that the distortion can be quantified, compared across
models, and eventually used for digital predistortion (DPD).

The repository already contains a working numpy/scipy framework: an OFDM
stimulus generator, a synthetic memory-nonlinear PA, testbed-capture emulation
and loading, a memory-polynomial (MP) baseline, a real-valued time-delay neural
network (RVTDNN), NMSE/ACPR/EVM metrics, an end-to-end comparison script, and
unit tests. Other architectures discussed here (causal 1D CNN/TCN, LSTM/GRU),
DPD, plotting utilities for training, measured-data validation and CI are
**specified or proposed only** and are listed in §8–§9.

Neural models are a candidate, not a guaranteed improvement: results in
`results/results.md` show that MP models capture most of the error at moderate
back-off at far lower cost, and the neural model pays off mainly under strong
compression. All conclusions come from a simulated PA until validated on real
captures.

## 1. Purpose and scope

* **Characterization** – quantify how a PA distorts a signal (AM/AM, AM/PM,
  memory, spectral regrowth) for given operating conditions.
* **Behavioural (forward) modelling** – fit a model `x[n] -> y_hat[n]` that
  reproduces the PA output, with accuracy and complexity (parameters, MACs per
  sample) reported side by side.
* **DPD (out of current scope)** – a forward model is a prerequisite for DPD but
  is not a predistorter. DPD needs an inverse or indirect-learning design and
  validation of the cascaded predistorter + PA.

## 2. PA imperfections: definitions and why they matter

Notation: complex baseband input `x[n] = r[n]·e^{jφ[n]}`, output `y[n]`.

| Imperfection | Definition | Effect on the signal | Why it matters |
| --- | --- | --- | --- |
| **AM/AM distortion** | Amplitude-to-amplitude nonlinearity: output envelope `|y|` is not proportional to input envelope `|x|`. Gain `|y|/|x|` falls (compresses) as drive approaches saturation. | Peaks are clipped/compressed; constellation points at the outer ring shrink. | Raises EVM and NMSE; main source of spectral regrowth together with AM/PM. Sets how much back-off is needed. |
| **AM/PM distortion** | Amplitude-to-phase conversion: phase of `y` relative to `x`, `∠y − ∠x`, depends on `|x|`. | Phase rotation that varies with instantaneous amplitude; constellation twisting. | Not removable by a fixed phase/gain correction; must be modelled (or predistorted) as a function of envelope. Wideband PA models must reproduce it, not just compression. |
| **Memory effects** | The present output depends on past inputs or internal state (bias networks, matching networks, trapping, electro-thermal dynamics), not only the current sample. AM/AM and AM/PM then appear as "clouds" rather than curves, and distortion varies with signal bandwidth. | Dispersion of the AM/AM scatter; frequency-dependent, asymmetric distortion. | A memoryless model saturates at a high error floor; models need delayed taps or state. Memory depth sets MP memory, RVTDNN window or TCN receptive field. |
| **I/Q imbalance** | Gain and/or phase mismatch between the in-phase and quadrature paths of the modulator/demodulator, producing an image of the signal at the mirrored frequency. | Mirror-frequency image; constellation skew. | A transceiver impairment, not a PA property, but present in any measurement chain and in the observation receiver in DPD loops; it limits achievable EVM/NMSE and can be mistaken for PA distortion. |
| **DC offset** | A constant complex offset added at baseband (mixer/DAC/ADC leakage); appears as carrier leakage at the centre frequency. | Constellation shifted from the origin. | Biases fitted models and EVM if not removed or modelled. Remove (or model) it consistently in all captures. |
| **Intermodulation distortion (IMD)** | Spectral products created when a nonlinearity mixes frequency components, e.g. IMD3 at `2f₁−f₂`, `2f₂−f₁` and IMD5 at `3f₁−2f₂`, ... . For wideband signals the products merge into spectral regrowth around the channel. | In-band error plus out-of-band energy in adjacent channels. | Directly limits ACPR and spectral-mask compliance; higher odd orders require sufficient sampling rate (≳3–5× bandwidth) to observe. |
| **Thermal drift** | Slow change of PA gain, phase and bias with junction/package temperature (self-heating from the signal envelope and ambient changes). Time constants range from µs to seconds. | Response changes between captures or across a long capture. | A model trained on one thermal state may degrade on another; captures should record warm-up/conditions and train/test splits should cover them. Fast thermal tails are one cause of memory effects. |

Related impairments that appear in measurements but are not PA distortion:
receiver noise, ADC quantisation and clipping, and time/gain misalignment
between `x` and `y`. They are emulated in `rfpa/signals.py` so models can be
tested against realistic data.

### Terminology

| Term | Meaning |
| --- | --- |
| **Back-off (IBO)** | Mean input power below the saturation level, in dB. Lower back-off ⇒ stronger distortion. |
| **Static nonlinearity** | Output depends only on current input (AM/AM, AM/PM curves). |
| **Wiener–Hammerstein** | Linear filter → static nonlinearity → linear filter. Linear filter + nonlinearity alone is a Hammerstein structure. |
| **Behavioural model** | Input/output model fitted from data without circuit-level detail. |
| **DPD** | Digital predistortion: an inverse-like block ahead of the PA so the cascade is more linear. |

## 3. Why consider deep learning?

Memory polynomials and Volterra-family models are compact, interpretable and
trained by least squares, but their number of coefficients grows quickly with
nonlinear order and memory depth. Neural networks learn nonlinear temporal
relations from data with flexible features and parameter sharing, which can pay
off for strong compression and complicated memory. The trade-offs are more
training effort, data needs, reduced interpretability and, usually, higher
complexity per sample. Every neural result must therefore be compared with a
memoryless and an MP baseline on identical data and metrics.

## 4. Model architectures and trade-offs

| Architecture | Status | Strengths | Trade-offs |
| --- | --- | --- | --- |
| Memoryless polynomial | **Implemented** (`MemoryPolynomial(memory=1)`) | Simplest reference; shows how much error is due to memory. | Cannot capture memory; high error floor. |
| Memory polynomial (MP) | **Implemented** (`rfpa/models.py`) | Least-squares fit, tiny cost, strong baseline at moderate back-off. | Terms grow with order × memory; weak under strong compression and for complicated dynamics. |
| RVTDNN (numpy MLP) | **Implemented** (`rfpa/models.py`) | Inputs: I, Q and `|x|` over a causal window of `memory` taps; two real outputs (I, Q). Best NMSE under strong compression. | Memory limited to the window; ~10× more MACs than MP; trained by Adam on MSE in numpy (no GPU). |
| Causal 1D CNN / TCN | Proposed | Weight sharing and dilation give long receptive fields cheaply; parallel training. | Must preserve causality (padding/crop) and cover the PA memory; needs a DL framework dependency. |
| LSTM/GRU | Proposed | Hidden state can represent long or slow (thermal) dynamics. | Sequential compute, state handling across batches; use unidirectional models for causal PA behaviour. |

Tensor conventions for future torch models: input `(batch, features, time)`
with features such as `I, Q, |x|, |x|²`; output `(batch, 2, time)` for
`Re(y_hat), Im(y_hat)`. The RVTDNN uses windowed features of shape
`(samples, 3·memory)` → `(samples, 2)`. Test future-leakage (changing future
input must not change earlier outputs); a shape test does not prove causality.

## 5. Synthetic PA environment and its limitations

`rfpa/pa.py` provides the ground truth:

* `rapp` – Rapp solid-state model: AM/AM compression, no AM/PM.
* `saleh` – Saleh model: AM/AM and AM/PM.
* `wiener_hammerstein_pa` – input IIR/FIR memory filter → Saleh (or Rapp)
  nonlinearity → output FIR filter, producing memory-dependent AM/AM, AM/PM and
  spectral regrowth.

`rfpa/signals.py` generates the stimulus (`ofdm_signal`: band-limited QPSK-OFDM,
unit average power), sets the drive (`scale_to_backoff`), emulates a bench
capture (`emulate_testbed_capture`: fractional delay, receiver noise at a
given SNR, ADC quantisation), aligns data (`align`) and loads real captures
(`load_testbed_capture`, `.npz` with `x`, `y`, or `.csv`).

**Limitations – read before trusting results:**

* Parameters are generic and not fitted to any physical device; the PA is
  time-invariant, so **thermal drift is not modelled**.
* **I/Q imbalance, DC offset and multi-tone IMD tests are not implemented**;
  only the broadband IMD seen as spectral regrowth appears.
* Memory is short, linear and filter-based; real slow memory (trapping,
  thermal) is absent.
* The stimulus has no cyclic prefix and is not a standards-compliant waveform.
* Train and test come from one realisation (first/second half of a capture), so
  generalisation to other drive levels, bandwidths and conditions is untested.
* Results validate the framework, not any real PA; verify with captures
  (see `docs/01_test_data_and_testbed.md`).

## 6. Workflow

```text
stimulus -> back-off scaling -> PA (synthetic or measured) -> [testbed effects] -> align
   -> split -> train -> evaluate (NMSE / ACPR / EVM, params, MACs) -> analyse
```

1. **Stimulus generation** – `ofdm_signal(...)`, then `scale_to_backoff(...)`.
   Record sample rate, bandwidth, back-off and seeds.
2. **PA response** – `wiener_hammerstein_pa(x)` for simulation, or load a
   measured capture. Optionally `emulate_testbed_capture` and `align`.
   `rfpa.experiment.make_data` wraps these steps.
3. **Training** – `evaluate` fits each model on the first part of the data
   (`split=0.5`). MP uses least squares; RVTDNN uses Adam on MSE. Fit
   normalisation on training data only.
4. **Evaluation** – predict on the held-out remainder; report NMSE, ACPR, EVM,
   real parameters and real MACs per sample.
5. **Analysis** – compare models per back-off, inspect AM/AM and AM/PM and the
   spectra (`results/pa_characteristics.png`, `results/nmse_vs_backoff.png`,
   `results/results.md`, `docs/03_analysis.md`).

Run: `pip install -r requirements.txt && python scripts/run_comparison.py [--fast] && pytest tests`.

## 7. Metrics

All in `rfpa/metrics.py`. State the convention with every number.

| Metric | Definition as implemented | Notes |
| --- | --- | --- |
| **NMSE** (`nmse_db`) | `10·log10(Σ|y − ŷ|² / Σ|y|²)` dB. | Lower is better. Requires aligned, same-gain `y`, `ŷ`. |
| **ACPR** (`acpr_db`) | Welch PSD (fs = 1, 1024 points) of the signal; power in the adjacent channels (the two channels of width `bw` centred at ±`bw` around the main channel) over main-channel power, worst side, dBc. Default `bw=0.25`, `guard=0`. | More negative is better. Applied to the *model output*; depends on bw, guard, window and FFT length. Always quote them. |
| **EVM** (`evm_percent`) | RMS error between reference and output after the best complex-gain fit, normalised to reference RMS, in %. | Operates on waveform samples, not demodulated symbols, so it is a waveform EVM; symbol-level EVM needs timing and demodulation (not implemented). |
| **AM/AM, AM/PM** | `|y|` vs `|x|` and `∠y − ∠x` vs `|x|` scatter/curves. | Plotted in `scripts/run_comparison.py`; summarise static behaviour only. With memory they appear as clouds. |
| **Complexity** | Real parameters and real MACs per sample (`n_params`, `macs_per_sample`). | MP basis generation is not counted. |

## 8. Implemented vs specified vs remaining work

### Implemented (code, tests, results)

* OFDM stimulus, back-off scaling, Rapp/Saleh/Wiener–Hammerstein PA, testbed emulation, alignment, capture loading (`rfpa/signals.py`, `rfpa/pa.py`).
* Memoryless/MP and RVTDNN models; NMSE/ACPR/EVM metrics; experiment helpers (`rfpa/`).
* Comparison script generating `results/` tables and figures (`scripts/run_comparison.py`).
* Unit tests in `tests/test_framework.py` covering signal power/back-off, PA compression, alignment, MP exact fit and model comparison.
* Documentation of test data, state of the art and analysis (`docs/`).

### Specified in this guide but not implemented

* Causal 1D CNN/TCN and LSTM/GRU models (and any deep-learning framework dependency).
* Modelling of I/Q imbalance, DC offset, thermal drift and multi-tone IMD tests.
* Training curves/plot utilities beyond those in the comparison script; PSD comparison plots as a reusable module.
* Symbol-level EVM.
* DPD (inverse / indirect learning) and cascade evaluation.
* Validation on measured data (loader exists, no dataset or results).
* Configuration files, separate train/evaluate CLIs with checkpoints, GitHub Actions workflows, `.github/copilot-instructions.md`.
* Tests for metrics (NMSE/ACPR/EVM edge cases) and `load_testbed_capture`.

## 9. Actions to be taken

### Immediate

1. Add unit tests for `nmse_db`, `acpr_db`, `evm_percent` (known-answer cases, scale/phase invariance of EVM, zero-reference handling) and `load_testbed_capture` (`.npz` and `.csv`).
2. Add validation (clear errors) for empty, mismatched-length, zero-power inputs in metrics and models.
3. Keep README, this guide and `results/results.md` consistent; regenerate results after any model/PA change.
4. Document the ACPR/EVM conventions in code docstrings (bandwidth, guard, normalisation).

### Short term

1. Make train/validation/test splits explicit (separate seeds, drive levels or captures) rather than the first/second half of one capture; fit normalisation on training data only.
2. Add I/Q imbalance, DC offset and a first-order thermal state to the synthetic PA as optional, explicitly parameterised stages, with tests of their signatures (image frequency, constant offset, slow gain drift).
3. Add a reusable plotting module: AM/AM, AM/PM, PSD overlay, training loss.
4. Add a causal TCN (or other sequence model), with a future-leakage test and receptive-field calculation; add the required dependency to `requirements.txt`.
5. Move experiment parameters into a configuration file and add train/evaluate scripts that save seeds, config and checkpoints.
6. Add a CI workflow running `pytest tests` and `python scripts/run_comparison.py --fast`.

### Future

1. Validate against measured captures (see `docs/01_test_data_and_testbed.md`) and report generalisation across back-off, bandwidth and temperature.
2. Indirect-learning DPD with cascade evaluation (NMSE, ACPR, EVM, output power, stability).
3. Generalized memory polynomial and Volterra baselines; hyperparameter sweeps (window, depth, kernel, dilation).
4. Symbol-level EVM with an actual demodulation chain.
5. Experiment tracking and model export.

## 10. Repository structure and responsibilities

```text
README.md                        Overview, quick start, headline results
pa_dl_characterization_guide.md  This canonical technical guide
requirements.txt                 Runtime/test dependencies: numpy, scipy, matplotlib, pytest
rfpa/
  signals.py                     OFDM stimulus, back-off scaling, testbed emulation, alignment, capture loading
  pa.py                          Ground-truth PA: Rapp, Saleh, Wiener–Hammerstein
  models.py                      MemoryPolynomial (incl. memoryless) and RVTDNN (+ parameter/MAC counts)
  metrics.py                     NMSE, ACPR, EVM
  experiment.py                  make_data, default_models, evaluate helpers
scripts/run_comparison.py        End-to-end experiments; writes tables and figures to results/
tests/test_framework.py          pytest unit tests
docs/01_test_data_and_testbed.md Realistic data sources and capture checklist
docs/02_state_of_the_art.md      Literature/state-of-the-art summary
docs/03_analysis.md              Analytical study of model trade-offs
results/                         Generated results.md and figures (regenerate with the script)
data/                            Place real captures here (.npz with x, y); contents are not committed
```

## 11. Contributor workflow

1. Read §2 and §5 to understand what is and is not modelled.
2. Run `pip install -r requirements.txt && pytest tests` to confirm a clean baseline.
3. Pick an item from §9; keep each pull request focused.
4. Add tests with every change; keep modules single-purpose (data generation does not train; training does not redefine metrics).
5. Re-run `python scripts/run_comparison.py [--fast]` and update `results/` and docs when numbers change.
6. Use identical data, split and metric conventions when comparing models; treat any simulated result as provisional until validated on measured data.
7. Do not commit large datasets or generated artefacts other than the `results/` files referenced by the docs.
