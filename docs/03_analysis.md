# 3. Analytical takeaways (see `results/results.md` for generated numbers)

**Imperfection model.** Memory filter `H1(z)` -> Saleh nonlinearity -> `H2(z)`.
For a Saleh/Rapp characteristic `y = F(|x|) e^{j Phi(|x|)} x`, a Taylor expansion gives odd-order
terms `x|x|^{2k}`. A third-order term `a3 x|x|^2` of a signal with bandwidth `B` produces
spectral regrowth over `3B` (ACPR) and in-band distortion (EVM); fifth order spreads over `5B`.
Hence odd-order polynomials with `K` up to 7-9 suffice at moderate back-off.

**Insights from the simulations**
1. *Memory matters most.* Going from the memoryless to the MP(M=3) model improves NMSE by ~16 dB;
   the static curve alone cannot explain the error because `H1`, `H2` produce frequency dependent distortion.
2. *Back-off sets the nonlinear order needed.* At 12 dB IBO the PA is nearly linear plus memory, and MP reaches
   about -40 dB; at 3 dB IBO higher-order, strongly saturated behaviour limits polynomial models (-24..-26 dB).
3. *Neural net advantage grows with compression.* RVTDNN is ~5-7 dB better than MP at 3 dB IBO, because a bounded
   `tanh` network represents saturation (not a finite Taylor series) well. At high back-off MP wins at far lower cost.
4. *Complexity.* MP(K=7,M=3): 24 real params / 48 MACs per sample; RVTDNN: 514 params / 480 MACs (10x), plus iterative training.
5. *Perfect vs imperfect.* An ideal linear PA keeps EVM 0 % and negligible adjacent leakage; the imperfect PA at 6 dB IBO
   yields ~20 % EVM and spectral regrowth (ACPR rises from < -90 dBc to ~-28 dBc, see `results/pa_characteristics.png`).
6. *Measurement artefacts* (noise, quantisation) cost ~0.5-1 dB NMSE here; the noise floor bounds the achievable NMSE.
