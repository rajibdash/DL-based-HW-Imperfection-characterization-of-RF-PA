
### Imperfect PA, 6 dB IBO, clean simulation

| Model | NMSE (dB) | ACPR (dBc) | EVM (%) | Real params | Real MACs/sample | Fit time (s) |
|---|---|---|---|---|---|---|
| Memoryless poly | -17.9 | -27.7 | 12.70 | 8 | 16 | 0.0 |
| MP(K=7,M=3) | -33.8 | -28.0 | 2.03 | 24 | 48 | 0.0 |
| MP(K=9,M=5) | -37.9 | -27.8 | 1.28 | 50 | 100 | 0.0 |
| RVTDNN(M=4,H=16x16) | -38.3 | -27.5 | 1.21 | 514 | 480 | 2.4 |

### Imperfect PA, 6 dB IBO, testbed-like capture

| Model | NMSE (dB) | ACPR (dBc) | EVM (%) | Real params | Real MACs/sample | Fit time (s) |
|---|---|---|---|---|---|---|
| Memoryless poly | -17.9 | -27.6 | 12.70 | 8 | 16 | 0.0 |
| MP(K=7,M=3) | -33.5 | -28.0 | 2.11 | 24 | 48 | 0.0 |
| MP(K=9,M=5) | -37.1 | -27.8 | 1.40 | 50 | 100 | 0.0 |
| RVTDNN(M=4,H=16x16) | -37.5 | -27.5 | 1.33 | 514 | 480 | 2.4 |

### Perfect (linear) vs. imperfect PA, no linearisation, 6 dB IBO

| Case | ACPR (dBc) | EVM (%) |
|---|---|---|
| Ideal linear PA | -94.1 | 0.00 |
| Imperfect PA | -27.7 | 20.52 |

### NMSE (dB) vs. input back-off

| Model | 3 dB | 5 dB | 7 dB | 9 dB | 12 dB |
|---|---|---|---|---|---|
| Memoryless poly | -17.2 | -17.6 | -17.8 | -18.0 | -18.2 |
| MP(K=7,M=3) | -25.9 | -27.5 | -29.5 | -32.5 | -38.7 |
| MP(K=9,M=5) | -24.0 | -25.9 | -28.8 | -32.8 | -40.7 |
| RVTDNN(M=4,H=16x16) | -31.3 | -32.6 | -33.3 | -33.5 | -32.3 |
