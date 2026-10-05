# Deep Learning-Based Hardware Imperfection Characterization for RF Power Amplifiers

## Executive summary

This repository describes a design for learning the behavior of an RF power
amplifier (PA) from complex baseband input/output signals. The intended path is
to generate or collect representative signals, pass them through a PA (or a
simulation), train a model to predict the output waveform, and evaluate how
well it reproduces both the waveform and its spectrum.

The motivation is practical: a PA driven efficiently near saturation distorts
signals, and its output can depend on recent signal history as well as current
amplitude. A learned behavioral model can represent these effects and can later
support analysis or digital predistortion (DPD). Neural networks are one
candidate family, not a guaranteed replacement for established polynomial or
Volterra models; comparisons against simpler baselines are part of the proposed
workflow.

**Current status:** this repository currently contains this guide, a short
`README.md`, and `.gitignore`. The Python modules, tests, configuration files,
and GitHub workflows described below are proposed structure and illustrative
design—not implemented or runnable project components yet.

## 1. Purpose and scope

A power amplifier raises the power of a radio-frequency signal before
transmission. Real devices are not perfectly linear: output amplitude and phase
vary with input level, and the response may depend on earlier samples, operating
conditions, and the signal bandwidth. These effects can reduce modulation
accuracy and cause unwanted energy in neighboring channels.

This project aims to specify a reproducible behavioral-characterization
workflow:

1. Create or acquire complex input samples and record the corresponding PA
   output under known operating conditions.
2. Prepare aligned input/output sequences and split them into independent
   training, validation, and test sets.
3. Fit a model that maps input history to output samples.
4. Evaluate time-domain prediction and signal-quality/spectral metrics on data
   that was not used to fit the model.
5. Inspect plots and record the data, configuration, and model needed to
   reproduce the result.

The initial focus is supervised, complex-baseband behavioral modeling. A model
that predicts PA output is not automatically a DPD system: predistortion
requires a separate inverse-modeling or indirect-learning design, followed by
validation of the cascaded predistorter-plus-PA system.

## 2. PA impairments and characterization targets

The most relevant effects depend on device, bandwidth, bias, temperature, and
measurement setup. Useful distinctions include:

* **Static nonlinearity:** output depends mainly on the current input level.
  It is often summarized by AM/AM and AM/PM curves.
* **Memory effects:** output also depends on recent samples. Matching networks,
  bias circuits, trapping, and electrothermal behavior can introduce effects at
  different time scales.
* **Other impairments:** I/Q imbalance, DC offset, measurement noise, and
  multi-tone intermodulation may matter in a wider system model. They are not
  all represented by the illustrative PA code in this guide.

| Term | Meaning and use |
| --- | --- |
| **AM/AM** | Amplitude-to-amplitude response: how output-envelope magnitude changes with input-envelope magnitude. Gain compression near saturation is a common example. |
| **AM/PM** | Amplitude-to-phase response: phase shift as a function of input-envelope magnitude. Both AM/AM and AM/PM curves are useful summaries, but do not fully describe a PA with memory. |
| **Memory effects** | Dependence of the present output on past inputs or internal state. A memory model needs causal history or state; a memoryless curve cannot capture it. |
| **NMSE** | Normalized mean-square error, commonly reported in dB as `10 log10(sum(|y - y_hat|^2) / sum(|y|^2))`. Lower (more negative) values indicate smaller prediction error under the stated normalization. |
| **ACPR** | Adjacent-channel power ratio: power in an adjacent channel relative to power in the assigned/main channel, often reported in dBc. Specify bandwidths, offsets, windowing, and whether one or both adjacent channels are included. |
| **EVM** | Error vector magnitude: RMS error between measured symbols and their ideal/reference symbols, normalized to a stated reference magnitude and usually expressed as a percentage or dB. It requires symbol/reference processing, not just arbitrary waveform samples. |
| **DPD** | Digital predistortion: a digital block intentionally applies an inverse-like distortion before the PA so the combined chain is more linear. Characterizing a PA is a prerequisite, not the same task as implementing DPD. |
| **Wiener–Hammerstein** | A block model with a linear dynamic filter before a static nonlinearity and another linear dynamic filter after it. A pre-filter followed by a nonlinearity alone is a Hammerstein-style cascade, not a complete Wiener–Hammerstein model. |

Metrics should be interpreted together. NMSE describes sample-wise error under a particular alignment and normalization; ACPR describes spectral regrowth; EVM describes modulation error after a defined receiver-style reference procedure. Report measurement conditions and metric conventions alongside every result.

## 3. Why consider deep learning?

Memory-polynomial and Volterra-family models are established, interpretable
baselines for PA modeling. Their parameter counts can grow as memory depth and
nonlinear order increase. Neural models offer another way to learn nonlinear
temporal relationships from examples, potentially with parameter sharing and
flexible feature representations.

That flexibility is not a guarantee of better accuracy, generalization, or
efficiency. Neural models require representative data, careful validation, and
more decisions about architecture and training. They may also be harder to
interpret and deploy. The project should therefore compare learned models with
a memoryless reference and a suitable memory-polynomial baseline under the same
data splits and evaluation conditions.

## 4. Candidate model architectures

The architectures below are options for a behavioral model
`x[n] -> y_hat[n]`. Inputs can be represented as I/Q channels, optionally
augmented with envelope-derived features. The model should receive only present
and past information when it is intended to represent a real-time causal PA.

| Architecture | Strengths | Trade-offs and intended use |
| --- | --- | --- |
| **Memory polynomial (baseline)** | Compact, established reference; easy to train and useful for checking whether a neural model adds value. | May need more terms or memory taps for complex wideband effects; not a neural architecture. Implement as a benchmark before drawing conclusions about deep learning. |
| **Real-valued time-delay neural network (RVTDNN)** | Uses a fixed window of recent I/Q samples and is straightforward to implement and inspect. | Window size is a direct memory limit; overlapping windows can be costly, and the model has no state beyond its input window. A good first learned baseline. |
| **Causal 1D CNN / temporal convolutional network (TCN)** | Convolutions share weights over time; dilation expands receptive field without requiring a recurrent step at each sample. Can be parallelized during training. | Padding and output alignment must preserve causality. Receptive field must cover relevant memory; dilation or depth that is too small misses effects, while excess capacity can overfit. A promising default for finite-memory, low-latency models. |
| **RNN / LSTM** | Hidden state can represent longer history and slower dynamics without a fixed explicit input window. | Sequential computation can limit throughput; state handling across batches and sequences needs care. A unidirectional model is causal, while a bidirectional LSTM uses future samples and is unsuitable for a strict streaming deployment. Useful for investigating long or slowly varying memory. |

Complex-valued layers are optional. A real-valued network operating on I/Q
channels can already predict complex output as two real channels; it should not
be described as a complex-valued network unless its operations and constraints
actually implement complex arithmetic.

An illustrative signal path is:

```text
Input: x[n] = I[n] + j Q[n]
   -> causal input window / derived features
   -> RVTDNN, causal 1D CNN/TCN, or unidirectional RNN
   -> two real output channels: Re(y_hat[n]), Im(y_hat[n])
```

The candidate feature vector may include `I`, `Q`, `|x|`, and `|x|^2`, but
feature choice must be consistent between training and inference. Avoid adding
future samples or computing normalization from the held-out test set.

## 5. Proposed data, training, and evaluation workflow

1. **Define the experiment.** Record sample rate, center frequency if relevant,
   signal bandwidth, waveform/modulation, input back-off or drive level, PA
   conditions, and measurement setup. Decide whether each example is simulated
   or measured. Save random seeds and configuration with generated data.
2. **Generate or acquire paired data.** Use the same synchronized stimulus for
   input `x[n]` and output `y[n]`. For synthetic data, vary PA parameters and
   operating conditions deliberately; for measured data, retain calibration,
   capture, and alignment metadata.
3. **Prepare sequences.** Check lengths, timing alignment, sample rate, clipping,
   and invalid samples. Apply any gain/phase correction consistently and record
   it. Fit normalization using training data only. If windows overlap, split
   the original captures or operating conditions before windowing to reduce
   leakage between splits.
4. **Create train/validation/test splits.** Use training data to fit weights,
   validation data to select architecture and hyperparameters, and test data
   once for final reporting. Where possible, hold out captures, drive levels,
   or PA conditions—not just randomly selected adjacent samples—to test
   generalization.
5. **Establish baselines.** Measure a simple memoryless or memory-polynomial
   model and a trivial reference such as a gain/phase-aligned linear fit. Keep
   data, preprocessing, and metric definitions consistent across models.
6. **Train the learned model.** Minimize a documented complex waveform loss
   (for example, equivalent MSE on real and imaginary components). A spectral
   loss can be explored as an additional term, but its transform, scaling,
   frequency weighting, and coefficient must be specified. Select checkpoints
   using validation results; do not tune on the test set.
7. **Evaluate and inspect.** Report NMSE with its alignment/normalization,
   ACPR with channel definitions, and EVM only when an appropriate reference
   symbol pipeline is defined. Plot AM/AM and AM/PM (noting that they summarize
   rather than fully represent memory), and compare power spectra on held-out
   data. Include uncertainty or repeated-seed results when feasible.
8. **Save a reproducible result.** Store configuration, data provenance or
   generation parameters, preprocessing, software versions, model checkpoint,
   and evaluation output. Keep large datasets and artifacts out of version
   control unless the project explicitly adopts a data-storage policy.

Training fits a forward PA model. DPD work is a later stage: train or derive a
predistorter, apply it before the PA, then evaluate the cascade on unseen
signals and verify both linearity and practical constraints such as output
power and stability.

## 6. Proposed repository layout

The following is a suggested target structure, not a description of files that
currently exist:

```text
pa-dl-characterization/
├── .github/
│   ├── copilot-instructions.md     # Domain conventions and contribution guidance
│   └── workflows/
│       ├── test.yml                # Fast lint, unit, and smoke checks
│       └── model-eval.yml          # Optional reproducible evaluation workflow
├── config/
│   └── base_experiment.yaml        # Validated signal, PA, model, and training settings
├── data/
│   ├── synthetic_generator.py      # Deterministic stimulus and PA simulation
│   └── README.md                   # Dataset provenance, formats, and handling
├── models/
│   ├── baseline_mp.py              # Reference memory-polynomial model
│   ├── rvtdnn.py                   # Fixed-window neural baseline
│   └── tcn_pa.py                   # Causal temporal-convolution model
├── scripts/
│   ├── train.py                    # Load config/data, train, and save checkpoints
│   └── evaluate.py                 # Evaluate checkpoints and save metrics/plots
├── tests/
│   ├── test_data.py                # Generator and preprocessing invariants
│   ├── test_models.py              # Shapes, causality, and finite outputs
│   └── test_metrics.py             # Metric definitions and edge cases
├── utils/
│   ├── metrics.py                  # NMSE and carefully specified ACPR/EVM helpers
│   └── plotting.py                 # AM/AM, AM/PM, and spectrum figures
├── requirements.txt                # Pinned or bounded runtime dependencies
└── README.md                       # Installation, quick start, and links to this guide
```

Keep each module focused: data generation should not silently train a model;
training should not redefine metrics; evaluation should consume a saved
checkpoint and explicit configuration. The exact structure can be simplified
for an initial prototype, but the README should always distinguish available
commands from planned ones.

## 7. Illustrative implementation sketches

The snippets in this section show possible starting points only. They are
documentation examples, not files in this repository, and have not been
validated as a production-ready package. They omit configuration management,
typing, tests, batching, checkpointing, and several signal-processing details.

### 7.1 Synthetic PA and stimulus

A Rapp curve provides a simple smooth AM/AM compression model. Combining it
with an amplitude-dependent phase shift gives a useful memoryless starting
point. A pre-filter can add linear memory, but this alone does not implement
thermal state or the full Wiener–Hammerstein structure.

```python
import numpy as np
from scipy import signal


class SyntheticPA:
    def __init__(self, v_sat=1.0, smoothness=2.0, memory_depth=5):
        self.v_sat = v_sat
        self.p = smoothness
        self.b_filter = signal.firwin(memory_depth, cutoff=0.4)

    def rapp_model(self, r):
        return r / np.power(
            1.0 + np.power(r / self.v_sat, 2.0 * self.p),
            1.0 / (2.0 * self.p),
        )

    def forward(self, x):
        x_mem = signal.lfilter(self.b_filter, [1.0], x)
        r = np.abs(x_mem)
        theta = np.angle(x_mem)
        r_out = self.rapp_model(r)
        theta_out = theta + 0.25 * np.power(r / self.v_sat, 2.0)
        return r_out * np.exp(1j * theta_out)
```

This sketch intentionally omits noise so the deterministic signal path is
clear. A more complete generator should define its random generator/seed,
calibrate noise to a stated SNR and signal-power reference, model pre- and
post-nonlinearity filters if claiming Wiener–Hammerstein behavior, and add a
thermal state only with an explicit update equation and time constant. The
stimulus-generation idea in the original sketch—filtered random QPSK symbols—is
not a standards-compliant OFDM waveform. A realistic OFDM generator needs
subcarrier mapping, IFFT/CP processing, oversampling, and appropriate filtering
or windowing.

### 7.2 Causal temporal convolution model

A TCN can accept tensors shaped `(batch, features, time)` and emit two output
channels for predicted I and Q. A production implementation must test that
changing future input samples cannot change earlier outputs, verify padding and
crop alignment, and calculate the receptive field against the intended PA
memory. The small architecture below is only a shape-level illustration.

```python
import torch
import torch.nn as nn


class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=self.pad, dilation=dilation,
        )
        self.act = nn.PReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.res = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        out = self.conv1(x)
        out = out[:, :, :-self.pad] if self.pad else out
        out = self.conv2(self.act(out))
        return self.act(out + self.res(x))


class PATCNModel(nn.Module):
    def __init__(self, in_features=4, hidden_dim=32, num_blocks=3):
        super().__init__()
        blocks = []
        for i in range(num_blocks):
            channels = in_features if i == 0 else hidden_dim
            blocks.append(
                TemporalBlock(channels, hidden_dim, dilation=2**i)
            )
        self.network = nn.Sequential(*blocks)
        self.head = nn.Conv1d(hidden_dim, 2, kernel_size=1)

    def forward(self, x):
        return self.head(self.network(x))
```

For strict streaming, causal padding and receptive-field behavior should be
tested explicitly; passing a shape check is not proof of causality. Training
also needs a well-defined mapping between feature channels and the output
samples, including any warm-up samples affected by filter state.

### 7.3 Metric sketches

NMSE can be computed directly for aligned complex arrays. A minimal ACPR
calculation needs substantially more conventions than the example below:
channel offsets and bandwidths, windowing, FFT length, sample rate, and
integration on both sides should be explicit. EVM additionally requires symbol
timing, demodulation, and a defined reference.

```python
import numpy as np


def compute_nmse(y_true, y_pred):
    error_power = np.sum(np.abs(y_true - y_pred) ** 2)
    reference_power = np.sum(np.abs(y_true) ** 2)
    return 10.0 * np.log10(error_power / reference_power)
```

Guard against zero reference power, mismatched/empty arrays, and non-finite
values in a real metrics module. Unit tests should cover these cases and pin
down whether reported ACPR is a signed ratio (typically negative dBc) or its
positive attenuation.

## 8. What is done vs. what remains

### Present in this repository

* A conceptual guide describing PA impairments, candidate architectures,
  suggested modules, and automation ideas.
* An illustrative synthetic PA, TCN, metric, and workflow sketch embedded in
  the guide.

The embedded examples are not importable project code; there is no package,
dependency manifest, dataset, configuration, training entry point, test suite,
or configured GitHub Actions workflow at present.

### Suggested implementation order

1. **Agree on scope and conventions:** choose supported waveform/data formats,
   sample and power normalization, target deployment constraints, metric
   conventions, and configuration schema.
2. **Implement deterministic data utilities:** synthetic stimulus and PA
   generator, optional measured-data loader, explicit seeds, and documented
   metadata. Add tests for shapes, reproducibility, and basic physical behavior.
3. **Implement baselines and models:** start with a memory-polynomial reference
   and RVTDNN or causal TCN. Add tests for output shape, finite values, and
   causality; include a unidirectional recurrent model only if it addresses a
   concrete long-memory need.
4. **Add training and evaluation entry points:** config-driven data splits,
   normalization, checkpoint selection, logging, metrics, and artifact output.
   Define a schema and fail clearly on missing or invalid settings.
5. **Add plots and realistic validation:** AM/AM, AM/PM, and PSD/ACPR plots,
   followed by evaluation on held-out captures or operating conditions.
   Implement EVM only when symbol-level reference processing is available.
6. **Automate lightweight checks:** run formatting/linting, unit tests, and a
   short deterministic smoke test in CI. Add evaluation artifacts only after
   the local workflow is reproducible and resource-bounded.
7. **Investigate DPD separately:** define the learning architecture and
   stability constraints, then validate the predistorter-plus-PA cascade rather
   than treating forward-model accuracy as proof of linearization.

## 9. Copilot and workflow guidance

Automation should make small, reviewable implementation steps easier; it does
not replace RF validation or engineering review.

* Add `.github/copilot-instructions.md` when the project has agreed conventions.
  It should tell contributors to preserve complex-sample alignment, avoid
  future-sample leakage in causal models, document units and normalizations,
  seed stochastic experiments, and add tests with implementation changes.
* Use focused prompts that name a module, input/output contract, acceptance
  tests, and constraints. For example: “Implement a causal TCN accepting
  `(batch, features, time)` and returning aligned I/Q output; add shape and
  future-leakage tests.”
* Keep CI quick and deterministic: lint, unit tests, and a tiny synthetic smoke
  run are suitable pull-request checks. Do not make routine CI perform
  expensive hyperparameter sweeps or depend on proprietary measurement data.
* Run full training and parameter sweeps in a suitable experiment environment.
  Record configuration, seed, code revision, data provenance, and results;
  publish compact reports/plots as artifacts where practical.
* Treat agent-generated code and metrics as proposals. Review signal-processing
  assumptions, run tests, compare baselines, and validate conclusions on
  representative held-out data before using a result for hardware or DPD.
