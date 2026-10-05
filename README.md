# Deep Learning-Based Hardware Imperfection Characterization of RF Power Amplifiers

This repository is a lightweight Python framework for studying RF power-amplifier (PA) nonlinearities and memory effects. It generates reproducible OFDM-like signals, passes them through a simulated PA, and compares conventional behavioral models with a neural model. The goal is to understand model accuracy and computational cost as PA compression increases, and to provide a starting point for validation with measured captures.

## PA imperfections and their impact

The simulated PA includes gain compression (AM/AM), amplitude-dependent phase shift (AM/PM), and memory from filtering before and after the nonlinearity. In real transmitters, these effects can distort modulation quality and cause spectral regrowth, motivating accurate behavioral models and, ultimately, linearization such as digital predistortion (DPD).

## Modeling approach and workflow

The current benchmark uses a Wiener–Hammerstein-style PA: an input memory filter, a Saleh nonlinearity, and an output filter. It compares:

| Model | Why it is included |
|---|---|
| Memoryless polynomial | Simple reference that does not model memory |
| Memory polynomial (MP) | Interpretable, low-cost model for nonlinear memory |
| RVTDNN | Neural tapped-delay model to compare accuracy under stronger compression |

The run generates a band-limited OFDM-like input, scales it to the selected input back-off (IBO), simulates PA output, optionally emulates measurement noise and ADC quantization, aligns the pair, and fits on the first half of the samples. The second half is used for evaluation with NMSE, ACPR, EVM, parameter count, and multiply-accumulates per sample. The benchmark script currently generates simulated and testbed-like data; it does not accept a measured capture as a command-line input.

## Getting started

Requires Python and the packages listed in [`requirements.txt`](requirements.txt).

```bash
python -m pip install -r requirements.txt
python scripts/run_comparison.py --fast
pytest tests
```

Omit `--fast` to run the longer RVTDNN training used for the reported benchmark. Running the script updates `results/results.md` and the figures in `results/`.

## Test data and testbed requirements

The simulation provides controlled data for initial comparisons, while measurement captures are needed to establish how well results transfer to real hardware. Practical sources include a bench setup (signal generator, PA, and vector signal analyzer), an SDR loopback, or public PA/DPD datasets. Capture complex baseband input and output pairs (`x`, `y`) at multiple drive levels; use a band-limited waveform, avoid receiver clipping, and align and normalize the captures before evaluation.

Real captures can be loaded with `rfpa.signals.load_testbed_capture` from an `.npz` file containing `x` and `y`, or from CSV columns `xI,xQ,yI,yQ`. See [test data and testbed requirements](docs/01_test_data_and_testbed.md) for the capture checklist and more detail. The included testbed-like emulation adds delay mismatch, receiver noise, and ADC quantization to simulated output; it is not a substitute for hardware measurements.

## State of the art models

Memory polynomials and generalized memory polynomials remain useful, interpretable baselines; Volterra models can be expensive as memory and nonlinear order grow. Neural approaches such as RVTDNNs, time-delay CNNs, and recurrent networks offer alternatives for complex memory and strong compression, often at greater computational and training cost. This repository implements only the memoryless polynomial, MP, and RVTDNN models above; the broader model families are discussed in [state of the art models](docs/02_state_of_the_art.md).

## Results and conclusions

At 6 dB IBO in clean simulation, the benchmark reports:

| Model | NMSE (dB) | EVM (%) | Real parameters | MACs/sample |
|---|---:|---:|---:|---:|
| Memoryless polynomial | -17.9 | 12.70 | 8 | 16 |
| MP (K=7, M=3) | -33.8 | 2.03 | 24 | 48 |
| MP (K=9, M=5) | -37.9 | 1.28 | 50 | 100 |
| RVTDNN (M=4, H=16×16) | -38.3 | 1.21 | 514 | 480 |

Memory effects account for much of the error that the static model cannot explain; MP captures much of that behavior at low cost. At 3 dB IBO, RVTDNN improves NMSE by roughly 5–7 dB over MP, while using about 10 times as many MACs in the listed configurations. At higher back-off, MP can approach -40 dB NMSE at substantially lower cost. These are simulation results, not claims of measured-hardware performance. See [`results/results.md`](results/results.md) for clean and testbed-like comparisons, the IBO sweep, and PA-level results; [analytical takeaways](docs/03_analysis.md) discusses their interpretation.

## Next steps / roadmap

- Validate the models using aligned real PA captures at multiple power levels.
- Add repeatable train/validation/test splits and report results across capture conditions.
- Expand comparisons to generalized memory polynomial and hybrid models.
- Explore DPD only after forward behavioral models have been validated against measurements.

## Documentation and repository layout

- [Technical guide](pa_dl_characterization_guide.md): background on PA impairments, model families, workflow, and broader directions.
- [Test data and testbed requirements](docs/01_test_data_and_testbed.md): realistic data sources and capture preparation.
- [State of the art models](docs/02_state_of_the_art.md): conventional and neural behavioral-model families.
- [Analytical takeaways](docs/03_analysis.md): interpretation of the simulation and complexity results.
- [`results/`](results/): generated tables and PA/model figures.
- [`rfpa/`](rfpa/): signal generation and loading, PA model, behavioral models, metrics, and experiment helpers.
- [`scripts/run_comparison.py`](scripts/run_comparison.py): end-to-end benchmark.
- [`tests/`](tests/): framework tests.
- [`data/`](data/): location for local captures; data files are not included.
