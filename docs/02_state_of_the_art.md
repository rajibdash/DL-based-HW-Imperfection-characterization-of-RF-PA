# 2. State of the art models for PA behavioural modelling

Summary of the commonly cited literature families (from background knowledge; verify references before citing).

## Conventional
| Model | Idea | Notes |
|---|---|---|
| Static AM/AM-AM/PM (Saleh 1981, Rapp 1991) | Memoryless compression + phase | Cheap, no memory. |
| Memoryless polynomial | Odd-order polynomial of envelope | Fails with wideband signals. |
| Volterra series | General nonlinear + memory | Parameter count explodes. |
| Memory polynomial (MP, Kim & Konstantinou 2001) | Diagonal Volterra | LS-fit, linear in parameters; industry baseline. |
| Generalised MP (GMP, Morgan 2006) | MP + lead/lag envelope cross-terms | Better for strong memory. |
| Wiener / Hammerstein / Wiener-Hammerstein | Filter - nonlinearity - filter | Compact physical structure. |
| Dynamic deviation reduction Volterra (Zhu 2006) | Pruned Volterra | Complexity-controlled. |

## Neural network based
| Model | Idea |
|---|---|
| RVTDNN (Liu, Boumaiza, Ghannouchi 2004) | Real-valued I/Q tapped-delay MLP. |
| Augmented RVTDNN (Zhu 2008) | Adds envelope terms to inputs. |
| TDNN / ARVTDNN, Time-delay CNN | Convolutional front end for memory. |
| RNN / LSTM / GRU, Transformer | Learn long memory; costlier. |
| Physics-informed / hybrid (MP + NN) | Combine structure and flexibility. |
| Pruned / quantised NNs, OpenDPD benchmark | Hardware-friendly complexity reduction. |

## Take-aways
* MP/GMP are strong baselines for moderate nonlinearity; LS fit is closed form.
* NNs shine under strong compression/cross-coupled effects but cost 10x more MACs and need training.
* Fair comparison needs NMSE/ACPR/EVM **and** parameters / MACs per sample.
