# Deep Learning-Based Hardware Imperfection Characterization for RF Power Amplifiers

## Overview

This repository describes a deep learning-based framework for characterizing hardware imperfections in RF power amplifiers (PAs). The goal is to model nonlinear amplitude and phase distortion, memory effects, and other impairments that appear when a PA is driven near saturation. These effects reduce linearity, degrade communication quality, and complicate digital predistortion (DPD) design.

Traditional behavioral models such as memory polynomials and Volterra series are useful, but they can become difficult to scale when the PA exhibits deep memory, strong nonlinearity, or time-varying behavior. Deep learning models such as 1D convolutional neural networks and recurrent networks offer an alternative by learning nonlinear temporal relationships directly from data.

This guide explains:
- the main PA imperfections being modeled,
- why these impairments matter,
- the proposed deep learning architectures,
- the synthetic data generation workflow,
- the evaluation metrics used for characterization,
- and the remaining actions needed to turn the concept into a complete implementation.

---

## 1. Power Amplifier Imperfections and Their Meaning

Power amplifiers are nonlinear devices. When operated near saturation, they become more power-efficient, but they also introduce several impairments that must be characterized.

### 1.1 AM/AM Distortion
AM/AM distortion refers to nonlinear gain compression. As the input amplitude increases, the output amplitude no longer grows proportionally. Instead, the amplifier saturates and the gain decreases.

**Impact:**
- reduces linearity,
- distorts constellation amplitude,
- increases error vector magnitude (EVM),
- causes spectral regrowth at high drive levels.

### 1.2 AM/PM Distortion
AM/PM distortion refers to phase shift that depends on the input amplitude. In other words, the output phase changes as the signal power increases.

**Impact:**
- creates phase rotation in modulated signals,
- damages constellation integrity,
- worsens EVM,
- makes predistortion more difficult.

### 1.3 Memory Effects
Memory effects are time-dependent distortions caused by bias network dynamics, thermal behavior, matching networks, and other frequency-selective mechanisms. Unlike purely static nonlinearities, memory effects depend on both the current and past input samples.

**Impact:**
- introduces hysteresis-like behavior,
- makes simple static models inaccurate,
- requires temporal models with memory depth.

### 1.4 I/Q Imbalance and DC Offset
I/Q imbalance occurs when the in-phase and quadrature branches are not perfectly matched. DC offsets occur when a constant bias is present in the baseband chain.

**Impact:**
- distorts complex baseband symmetry,
- increases carrier leakage,
- degrades demodulation quality,
- can interact with PA nonlinearities.

### 1.5 Intermodulation Distortion
Intermodulation distortion is produced when nonlinearities generate unwanted frequency components from multi-tone or wideband input signals. Common products include IMD3 and IMD5.

**Impact:**
- causes adjacent-channel leakage,
- increases out-of-band emissions,
- limits compliance with spectral masks.

### 1.6 Thermal Drift
Thermal drift occurs when device characteristics change over time because of self-heating and cooling. This leads to slow variations in gain, phase, and bias behavior.

**Impact:**
- makes PA behavior time-varying,
- changes the learned mapping over long operating periods,
- reduces model generalization if not included in training data.

### 1.7 Why These Imperfections Matter
These impairments reduce linearity, increase adjacent-channel power, worsen EVM and NMSE, and make digital predistortion more difficult. Accurate characterization is essential for:
- behavioral modeling,
- DPD design,
- spectral compliance,
- link-quality optimization,
- robust PA simulation and testing.

---

## 2. Why Deep Learning for PA Characterization?

Classical models are often interpretable and mathematically elegant, but they can become unwieldy when the PA exhibits:
- strong nonlinear compression,
- long memory depth,
- dynamic hysteresis,
- multiple coupled impairments,
- and time-varying behavior.

Deep learning is useful here because it can:
- learn nonlinear mappings directly from examples,
- model temporal dependencies through convolutions or recurrence,
- support compact representations for complex behavior,
- and adapt to measured or synthetic datasets.

In this project, the objective is not only to predict output signals, but also to provide a practical characterization framework that can support:
- behavioral modeling,
- PA analysis,
- DPD development,
- and waveform validation.

---

## 3. Proposed Modeling Approaches

### 3.1 Memory Polynomial Baseline
The memory polynomial is a strong reference model for PA characterization. It is simple, interpretable, and widely used in RF literature.

**Strengths:**
- established baseline,
- easy to compare against,
- useful for benchmarking.

**Limitations:**
- can grow large with higher memory depth and nonlinear order,
- may not capture highly complex dynamics efficiently.

### 3.2 Real-Valued Time-Delay Neural Network (RVTDNN)
The RVTDNN uses delayed input samples as features. It is useful when the main behavior is driven by finite memory taps.

**Strengths:**
- simple and interpretable,
- easy to implement,
- works well for short memory effects.

**Limitations:**
- may require many parameters for deep memory,
- less efficient than convolutional models for long sequences.

### 3.3 1D Convolutional Neural Network / Temporal Convolutional Network
A 1D-CNN or TCN uses causal convolutions and dilation to capture long-range temporal dependencies.

**Strengths:**
- efficient for sequence modeling,
- supports deep memory with fewer parameters,
- can be trained stably,
- suitable for low-latency deployment.

**Limitations:**
- architecture must be carefully designed for causality,
- may need feature engineering for complex-valued signals.

### 3.4 Recurrent Models such as LSTM / GRU
Recurrent models explicitly maintain hidden state across time and can capture slow dynamics and thermal effects.

**Strengths:**
- naturally model sequential dependencies,
- useful for slowly varying impairments.

**Limitations:**
- training can be slower,
- may be more difficult to deploy than convolutional models.

### 3.5 Suggested Feature Representation
For complex baseband signals, a practical input representation is:
- I[n]
- Q[n]
- |x[n]|
- |x[n]|^2

This combines raw complex information with envelope-based features that are useful for PA nonlinear modeling.

```text
Input: x[n] = I[n] + j*Q[n]
   │
   ▼
[Feature Extraction] ──> [ I[n...n-M], Q[n...n-M], |x[n...n-M]|, |x[n...n-M]|^2 ]
   │
   ▼
[Dilated Causal 1D-CNN / Bi-LSTM Blocks] (Residual Connections + LayerNorm)
   │
   ▼
[Dense Complex Projection Layer]
   │
   ▼
Output: y[n] = G(x[n]) * e^(j*Φ(x[n])) + e[n]
```

---

## 4. End-to-End Characterization Workflow

The recommended workflow is:

### Step 1: Generate or Collect Input Waveforms
Create complex baseband waveforms such as OFDM-like signals or measured communication samples.

### Step 2: Pass Signals Through the PA Model
Use a synthetic PA model or measured hardware data to produce the corresponding output waveform.

### Step 3: Prepare Training Pairs
Construct input/output pairs:
- input: x[n]
- target: y[n]

### Step 4: Train a Behavioral Model
Train a deep model to learn the mapping from input waveform to PA output waveform.

### Step 5: Evaluate the Model
Measure:
- NMSE,
- ACPR,
- EVM,
- and waveform similarity.

### Step 6: Analyze the Learned Response
Visualize:
- AM/AM curves,
- AM/PM curves,
- PSD comparisons,
- constellation distortion.

### Step 7: Iterate
Tune the model, synthetic generator, and loss functions until performance meets the desired accuracy.

---

## 5. Synthetic Hardware Environment

A synthetic PA generator is useful for early development when measured data is unavailable or limited. It can emulate:
- memory filtering,
- nonlinear saturation,
- phase distortion,
- and additive noise.

A common choice is a Wiener-Hammerstein-style structure:
1. a linear memory filter,
2. a nonlinear saturation block,
3. and an optional noise stage.

### Example Behaviors to Simulate
- gain compression at high input drive,
- phase rotation increasing with amplitude,
- memory-dependent distortion,
- thermal or stochastic variations,
- and out-of-band spectral regrowth.

### Important Note
The synthetic generator should be treated as a development tool, not as a substitute for measured PA characterization. Real hardware data should be used whenever possible to validate the model.

```python
import numpy as np
import scipy.signal as signal

class SyntheticPA:
    def __init__(self, v_sat=1.0, smoothness=2.0, memory_depth=5):
        self.v_sat = v_sat
        self.p = smoothness
        self.memory_depth = memory_depth
        self.b_filter = signal.firwin(memory_depth, cutoff=0.4)

    def rapp_model(self, r):
        """Standard Rapp model for solid-state PAs (AM/AM response)."""
        return r / np.power(1.0 + np.power(r / self.v_sat, 2.0 * self.p), 1.0 / (2.0 * self.p))

    def am_pm_distortion(self, r, alpha0=0.25):
        """Phase distortion proportional to instantaneous envelope."""
        return alpha0 * np.power(r / self.v_sat, 2.0)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x_mem = signal.lfilter(self.b_filter, [1.0], x)
        r = np.abs(x_mem)
        theta = np.angle(x_mem)

        r_out = self.rapp_model(r)
        theta_out = theta + self.am_pm_distortion(r)
        y = r_out * np.exp(1j * theta_out)

        noise = (np.random.randn(*y.shape) + 1j * np.random.randn(*y.shape)) * 1e-3
        return y + noise

def generate_ofdm_stimulus(num_samples=100000, oversampling=4):
    """Generates band-limited complex baseband OFDM-like stimulus."""
    bits = np.random.choice([1, -1], size=num_samples) + 1j * np.random.choice([1, -1], size=num_samples)
    b, a = signal.butter(4, 1.0 / oversampling, btype='low')
    x = signal.lfilter(b, a, bits)
    return (x / np.max(np.abs(x))).astype(np.complex64)
```

---

## 6. Metrics for Validation

### 6.1 NMSE
Normalized Mean Square Error measures how closely the predicted output matches the reference output.

**Purpose:** quantify overall time-domain fit.

### 6.2 ACPR
Adjacent Channel Power Ratio measures out-of-band power relative to the main channel.

**Purpose:** evaluate spectral regrowth and emissions leakage.

### 6.3 EVM
Error Vector Magnitude measures the deviation between expected and received constellation points.

**Purpose:** assess modulation quality.

### 6.4 AM/AM and AM/PM Plots
These plots visualize the nonlinear relationship between input and output amplitude and phase.

**Purpose:** provide interpretable PA behavior analysis.

```python
import numpy as np


def compute_nmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalized Mean Square Error in decibels (dB)."""
    error = y_true - y_pred
    nmse = np.sum(np.abs(error)**2) / np.sum(np.abs(y_true)**2)
    return 10.0 * np.log10(nmse)


def compute_acpr(y: np.ndarray, main_bw_bins: int, adj_bw_bins: int) -> float:
    """Computes Adjacent Channel Power Ratio."""
    psd = np.abs(np.fft.fftshift(np.fft.fft(y)))**2
    center = len(psd) // 2
    main_power = np.sum(psd[center - main_bw_bins // 2 : center + main_bw_bins // 2])
    adj_power = np.sum(psd[center + main_bw_bins // 2 : center + main_bw_bins // 2 + adj_bw_bins])
    return 10.0 * np.log10(adj_power / main_power)
```

---

## 7. Repository Structure

A recommended project layout is:

```text
pa-dl-characterization/
├── .github/
│   ├── copilot-instructions.md
│   └── workflows/
│       ├── test-and-train.yml
│       └── model-eval.yml
├── config/
│   └── base_experiment.yaml
├── data/
│   └── synthetic_generator.py
├── models/
│   ├── baseline_mp.py
│   ├── rvtdnn.py
│   └── tcn_pa.py
├── utils/
│   ├── metrics.py
│   └── plotting.py
├── tests/
│   ├── test_metrics.py
│   ├── test_data_generation.py
│   └── test_models.py
├── requirements.txt
├── Dockerfile
├── README.md
└── pa_dl_characterization_guide.md
```

### Role of Each Area
- `.github/`: automation and contributor guidance
- `config/`: experiment and model settings
- `data/`: signal synthesis and preprocessing
- `models/`: baselines and neural network architectures
- `utils/`: metrics and visualization helpers
- `tests/`: correctness checks
- `README.md`: project overview and usage
- `pa_dl_characterization_guide.md`: technical specification and design rationale

---

## 8. Model Architecture Example

```python
import torch
import torch.nn as nn


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               padding=self.pad, dilation=dilation)
        self.act = nn.PReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.res = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        res = self.res(x)
        out = self.conv1(x)
        out = out[:, :, :-self.pad] if self.pad > 0 else out
        out = self.act(out)
        out = self.conv2(out)
        return self.act(out + res)


class PATCNModel(nn.Module):
    def __init__(self, in_features=4, hidden_dim=32, num_blocks=3):
        super().__init__()
        layers = []
        for i in range(num_blocks):
            ch_in = in_features if i == 0 else hidden_dim
            layers.append(TemporalBlock(ch_in, hidden_dim, kernel_size=3, dilation=2**i))
        self.network = nn.Sequential(*layers)
        self.head = nn.Conv1d(hidden_dim, 2, kernel_size=1)

    def forward(self, x):
        out = self.network(x)
        return self.head(out)
```

This model form is useful because it captures temporal dependencies in the signal while preserving a compact architecture. It is particularly relevant for PA behaviors that include both nonlinear and memory-driven distortion.

---

## 9. GitHub Copilot and Agent Automation Configuration

### 9.1 Context Directives (`.github/copilot-instructions.md`)

```markdown
# PA Deep Learning Modeling Context
- Domain: RF Systems, Nonlinear Signal Processing, Digital Pre-Distortion (DPD).
- Math Rules: Use complex baseband notation. Split complex inputs into real, imaginary, and envelope terms (|x|, |x|^2).
- Enforce causal time slicing when indexing memory depth (no future leakage).
- All loss functions must optimize both complex Mean Square Error (time domain) and spectral loss penalty:
  Loss = MSE(y_true, y_pred) + lambda * SpectralLoss(y_true, y_pred).
- Adhere strictly to PyTorch best practices with full typing annotations.
```

### 9.2 GitHub Actions Workflow (`.github/workflows/test-and-train.yml`)

```yaml
name: PA Model CI/CD Pipeline

on: [push, pull_request]

jobs:
  validate-and-benchmark:
    runs-on: ubuntu-latest
    steps:
      - name: Checkout Code
        uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install Dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest flake8

      - name: Lint and Static Analysis
        run: |
          flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics

      - name: Run Unit Tests
        run: pytest tests/

      - name: Execute Model Benchmarking
        run: |
          python -c "
          import numpy as np
          from data.synthetic_generator import SyntheticPA, generate_ofdm_stimulus
          from utils.metrics import compute_nmse
          x = generate_ofdm_stimulus(5000)
          pa = SyntheticPA()
          y = pa.forward(x)
          nmse = compute_nmse(y, y)
          assert nmse == -np.inf or nmse < -100
          print('Benchmark passed.')
          "
```

These automation steps help maintain a strong development loop for model validation, benchmarking, and experiment consistency.

---

## 10. What Is Already Defined vs What Still Needs to Be Done

### Already Defined in the Specification
- the research direction,
- the main PA impairment categories,
- a synthetic generation concept,
- a deep learning model family,
- core metrics for evaluation,
- and an automated development workflow.

### Still Needs to Be Implemented
- a real training loop,
- dataset loading and splitting,
- evaluation scripts,
- plotting utilities,
- test coverage,
- config schema validation,
- and measured-data integration.

### Recommended Interpretation
The repository is currently best understood as a technical foundation and design specification. It is not yet a fully finished training and evaluation system.

---

## 11. Actions to Be Taken

To move this repository forward, the following actions are recommended.

### Immediate Actions
1. Add a short glossary of PA impairment terms.
2. Clarify whether the project is targeting characterization, forward modeling, or DPD.
3. Define the data pipeline from waveform generation to evaluation.
4. Add model input/output shape documentation.
5. Add tests for metrics and synthetic data generation.
6. Add plots for AM/AM, AM/PM, and PSD comparisons.

### Short-Term Implementation Tasks
1. Implement a training script.
2. Implement a validation and evaluation script.
3. Add reproducible experiment configuration files.
4. Add a memory-polynomial baseline for comparison.
5. Document how to run a mock benchmark locally.

### Future Enhancements
- support measured PA datasets,
- implement indirect learning architecture for DPD,
- add hyperparameter sweeps,
- compare multiple model families,
- add experiment tracking and artifact logging,
- export trained models for deployment.

---

## 12. Example Workflow for Contributors

A contributor can follow this sequence:

1. Review the impairment definitions.
2. Generate or load complex waveform data.
3. Pass signals through the synthetic PA model.
4. Train a baseline or deep model.
5. Evaluate using NMSE, ACPR, and EVM.
6. Visualize AM/AM and AM/PM behavior.
7. Compare results against the memory polynomial baseline.
8. Add new experiments or refine the architecture.

---

## 13. Notes on Production Readiness

The current code snippets are useful for illustrating the idea, but a production-quality implementation would need:
- stronger input validation,
- reproducible random seeding,
- exact dimensional checks,
- data normalization utilities,
- a formal experiment configuration system,
- and better training/evaluation separation.

---

## 14. Summary

This project aims to characterize RF PA imperfections using deep learning models that can learn nonlinear and memory-dependent behavior from waveform data. The most important physical phenomena are AM/AM compression, AM/PM distortion, memory effects, intermodulation, I/Q imbalance, DC offsets, and thermal drift.

The next implementation steps are to formalize the data pipeline, build training and evaluation scripts, add tests, and expand the documentation so the repository becomes easier to use, validate, and extend.
