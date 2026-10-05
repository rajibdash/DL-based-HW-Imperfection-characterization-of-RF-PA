# DL-based Hardware Imperfection Characterization of RF Power Amplifiers

Python (numpy/scipy) simulation framework to emulate PA imperfections (compression, AM/PM, memory),
characterise them with conventional and neural behavioural models and compare accuracy and complexity.

Full technical guide (imperfection definitions, metrics, status and actions): [pa_dl_characterization_guide.md](pa_dl_characterization_guide.md)

## Repository structure
```
pa_dl_characterization_guide.md   canonical technical guide
rfpa/            signals.py (OFDM, testbed emulation/loading), pa.py (PA ground truth),
                 models.py (Memory polynomial, RVTDNN), metrics.py, experiment.py
scripts/run_comparison.py   end-to-end experiments -> results/
tests/           pytest unit tests
docs/            01 test data & testbed, 02 state of the art, 03 analysis
results/         generated results.md and figures
data/            place real testbed captures here (.npz with x, y)
```

## Workflow
```
OFDM signal -> scale to back-off -> PA (imperfect) -> [testbed emulation: noise, ADC, delay] -> align
   -> train models on first half -> test on second half -> NMSE / ACPR / EVM + params / MACs
```
Run: `pip install -r requirements.txt && python scripts/run_comparison.py [--fast] && pytest tests`

## Questions addressed
1. Realistic test data: [docs/01_test_data_and_testbed.md](docs/01_test_data_and_testbed.md)
2. State of the art: [docs/02_state_of_the_art.md](docs/02_state_of_the_art.md)
3. Models implemented: memoryless polynomial, memory polynomial (MP), RVTDNN (numpy MLP); comparison table below.
4. Analytical study: [docs/03_analysis.md](docs/03_analysis.md)
5. This README + `results/results.md` summarise design, workflow and conclusions.

## Results (6 dB IBO, clean simulation; full tables in `results/results.md`)
| Model | NMSE (dB) | EVM (%) | Real params | MACs/sample |
|---|---|---|---|---|
| Memoryless poly | -17.9 | 12.70 | 8 | 16 |
| MP(K=7,M=3) | -33.8 | 2.03 | 24 | 48 |
| MP(K=9,M=5) | -37.9 | 1.28 | 50 | 100 |
| RVTDNN(M=4,H=16x16) | -38.3 | 1.21 | 514 | 480 |

Perfect (linear) vs imperfect PA without correction: EVM 0 % vs ~20 %, ACPR -94 vs -28 dBc.

## Conclusions
* Memory effects dominate the error of the static model; MP captures most of it at tiny cost.
* The neural model is best under strong compression (3 dB IBO: ~5-7 dB NMSE gain) but ~10x more complex.
* Recommended: MP/GMP at moderate back-off; NN (or hybrid) when PA is driven near saturation.
* Results use a simulated PA; validate with real captures (see docs/01).
