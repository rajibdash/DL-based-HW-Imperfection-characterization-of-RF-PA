# Deep Learning-Based Hardware Imperfection Characterization of RF Power Amplifiers

## Project overview

This repository is a Python framework for characterizing RF power-amplifier (PA) behavior from complex baseband waveforms. It generates OFDM-like signals, passes them through a simulated nonlinear PA with memory, and compares conventional behavioral models with a neural time-delay model. The goal is to quantify how well each model reproduces the PA output and to weigh accuracy against computational complexity.

The current experiments focus on AM/AM compression, AM/PM distortion, and memory effects. These impairments cause in-band distortion and spectral regrowth, affecting EVM and adjacent-channel emissions and making PA modeling—and ultimately digital predistortion (DPD)—more challenging. This repository evaluates forward behavioral models; it does not implement a DPD training or deployment pipeline.

## End-to-end workflow

```text
OFDM-like input → input-back-off scaling → memory + nonlinear PA
                → [optional testbed-like noise / quantization / delay]
                → alignment → fit on first half / test on second half
                → NMSE, ACPR, EVM, parameter and MAC comparison
```

The synthetic PA uses a Wiener–Hammerstein-style structure: memory filtering, a Saleh AM/AM–AM/PM nonlinearity, and output filtering. The testbed-like mode adds receiver noise and ADC quantization (and can model fractional delay), then aligns the input/output pair. The standard experiment uses a 50/50 chronological train/test split.

## Implemented models

| Model | Role | Comparison rationale |
|---|---|---|
| Memoryless polynomial | Static baseline | Shows what is missed when temporal memory is ignored. |
| Memory polynomial (MP) | Conventional nonlinear-with-memory baseline | Least-squares fit; compact, interpretable, and widely used in PA modeling. |
| RVTDNN | Real-valued time-delay neural network (NumPy MLP) | Learns a nonlinear mapping from delayed I/Q and envelope features; tests whether a neural model helps under stronger compression. |

The run compares a memoryless polynomial, two MP settings, and an RVTDNN. CNN/TCN, LSTM/GRU, Volterra, and generalized memory-polynomial approaches are discussed in the technical material or related-work notes, but are not implemented by the current experiment runner.

## Data and testbed guidance

The included results come from synthetic signals and a simulated PA—not measurements of a physical device. To move toward realistic characterization, the project supports loading aligned input/output IQ captures in `.npz` format (`x` and `y` arrays) or CSV format (columns `xI,xQ,yI,yQ`) with `rfpa.signals.load_testbed_capture`.

Potential sources include a bench setup (signal generator → PA under test → vector signal analyzer), an SDR loopback setup, or public PA/DPD datasets such as OpenDPD. Before comparing models, capture representative waveforms across input power/back-off levels, avoid ADC clipping, use adequate receiver SNR and sample rate, and keep independent captures for training and testing. See [test data and testbed guidance](docs/01_test_data_and_testbed.md) for the capture checklist and loader example. The current comparison script runs its built-in simulated cases; it does not accept a capture path as a command-line argument.

## Quick start

From the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/run_comparison.py --fast
pytest tests
```

Omit `--fast` for the longer RVTDNN training run. The script prints model-comparison tables and writes `results/results.md`, `results/nmse_vs_backoff.png`, and `results/pa_characteristics.png`; rerunning it regenerates these result files.

## Results and takeaways

At 6 dB input back-off (IBO) with clean simulated data, the existing experiment reports:

| Model | NMSE (dB) | EVM (%) | Real parameters | Real MACs/sample |
|---|---:|---:|---:|---:|
| Memoryless polynomial | -17.9 | 12.70 | 8 | 16 |
| MP (K=7, M=3) | -33.8 | 2.03 | 24 | 48 |
| MP (K=9, M=5) | -37.9 | 1.28 | 50 | 100 |
| RVTDNN (M=4, hidden 16×16) | -38.3 | 1.21 | 514 | 480 |

The deeper-memory MP and RVTDNN achieve similar accuracy in this case, while the RVTDNN uses substantially more parameters and MACs. The back-off sweep shows the neural model gaining about 5–7 dB NMSE over the polynomial baselines at 3 dB IBO; at higher back-off, MP is competitive at lower complexity. Without linearization, the simulated imperfect PA at 6 dB IBO has about 20.5% EVM and -27.7 dBc ACPR, versus 0% EVM and -94.1 dBc ACPR for the ideal linear reference. These are simulation results, not a claim of measured hardware performance.

Overall, memory effects explain much of the error in the static baseline. MP is a strong low-complexity choice at moderate back-off; a neural model can be useful under stronger compression when its additional compute and training cost are acceptable. Full tables, including testbed-like emulation and the back-off sweep, are in [results/results.md](results/results.md); analytical interpretation is in [docs/03_analysis.md](docs/03_analysis.md).

## Repository structure

```text
rfpa/                         Signal, PA, model, metric, and experiment modules
scripts/run_comparison.py     End-to-end comparison and result/figure generation
tests/test_framework.py      Tests for signals, PA, alignment, and model behavior
data/                         Location for user-provided captures (not included)
results/                      Results summary and generated figures
docs/                         Testbed, state-of-the-art, and analysis notes
pa_dl_characterization_guide.md  Detailed technical guide
README.md                     Project entry point and quick start
```

## Documentation

- [Technical guide](pa_dl_characterization_guide.md) — PA impairments, modeling approaches, workflow, metrics, and suggested development steps.
- [Test data and testbed](docs/01_test_data_and_testbed.md) — realistic data sources, capture checklist, emulation, and loading captures.
- [State of the art](docs/02_state_of_the_art.md) — conventional and neural PA behavioral-model families.
- [Analytical study](docs/03_analysis.md) — interpretation of the simulated results.
- [Detailed results](results/results.md) — model tables and input-back-off sweep.

## Next steps

- Validate the modeling workflow on measured PA captures and report performance across independent captures.
- Add validation splits and repeatable multi-seed experiments to assess generalization.
- Explore generalized memory-polynomial and hybrid MP/neural baselines under the same accuracy/complexity criteria.
- Extend impairment coverage (for example, I/Q imbalance or thermal drift) only when the data and evaluation protocol support it.
