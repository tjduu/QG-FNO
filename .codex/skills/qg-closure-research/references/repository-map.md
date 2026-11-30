# Repository map

Prepared for commit `cf3d3e9272f8de536fd5de9ac2229589cb284fec`.

## End-to-end data flow

1. `scripts/data/spinup.py` constructs the 1024-grid two-layer QG model and integrates a random initial state toward stationarity.
2. `scripts/data/generate_training_data.py` continues the fine model, samples every 16 fine steps (2 h), spectrally coarsens from 1024 to 64, and writes `training_data.npy`.
3. `scripts/data/generate_validation_data.py` is intended to create a separate validation trajectory, also stored as coarse spectral PV.
4. `scripts/train.py` constructs a 64-grid model, defines deterministic or stochastic `param_func`, and walks through the curriculum in `WINDOW_LENGTHS`.
5. `qg_closure/ml/training.py` differentiates through the JAX rollout and optimizes the time-averaged energy score or deterministic Euclidean distance.
6. `scripts/eval/weather_runs.py` makes 30-day predictions; `energy_score_vs_time.py` scores them.
7. `scripts/eval/long_runs.py` makes 100-year free runs; `spectrum_errors.py` compares stationary kinetic-energy spectra.
8. `scripts/figures/` turns those artifacts into paper figures.

## Core dynamics

- `qg_closure/core/grid.py::Grid`
  - Builds physical and real-FFT grids.
  - Stores `F_1`, `F_2` from deformation radius and layer depths.
  - Implements spectral inversion `qh -> ph` and the inverse map `ph -> qh`.
- `qg_closure/core/mechanisms.py::QGDynamicsWithFourierSmoothing`
  - Computes velocities from streamfunction, nonlinear PV flux divergence, beta terms, imposed upper-layer flow, and bottom friction.
  - Uses Fourier smoothing around nonlinear products for approximate dealiasing.
- `SpectralFilter`
  - Applies the small-scale exponential low-pass filter exactly after each dynamic step.
- `qg_closure/core/timesteppers.py::AB3`
  - Uses Euler-like first step, AB2 second step, then third-order Adams-Bashforth.
- `qg_closure/core/model.py::Model._evolve_one_step_stateless`
  - Predict closure increment `Mh`.
  - Optionally advance an auxiliary state `Rh` (unused in the main experiments).
  - Advance resolved QG dynamics.
  - Add `Mh` directly to spectral PV.
  - Apply exact mechanisms such as the spectral filter.

The JAX rollout state has 11 entries:

`(qh, rhs_m2, rhs_m1, random_key, tn, Mh, trainable_variables, non_trainable_variables, Rh, aux_trainable_variables, aux_non_trainable_variables)`.

`qh` has shape `(2, ny, nx//2 + 1)` and is complex. Neural-network input/output is physical-space real data with shape `(channels, ny, nx)`.

## Coarse-graining

`qg_closure/utils.py::coarsen_field` selects the Fourier modes supported by the coarse grid, rescales coefficients by the grid-size ratio squared, and returns coarse `qh`. The saved training and validation arrays therefore have shape `(time, 2, 64, 33)` and complex dtype.

Before training and evaluation, the coarse spectral low-pass filter is also applied. This matches the paper's coarse-graining description: spectral truncation followed by the coarse model's dissipation filter.

## Closure implementation

`scripts/train.py::param_func` is the definitive training-time closure path.

- Deterministic input: two standardized PV channels.
- Stochastic input: those two channels concatenated with two independent standard-Gaussian channels, giving four channels.
- Output: two physical-space model-error channels.
- Postprocessing: invert output scaling, transform with `rfft2`, set the zero mode to zero, multiply by `M_filter`, and return the spectral increment `Mh`.

The stochastic term is state-dependent and non-additive in general: the CNN jointly transforms state and noise. A fresh JAX key is split before each closure call.

`qg_closure/ml/nn.py::JamesNet` uses seven width-5, 64-channel convolutional stages when `hidden_layers=6`. Periodic padding preserves the spatial grid. Each stored stage, including the input, is projected to two channels by a width-1 convolution and all projections are summed. Batch normalization is applied after convolution stages with index greater than zero; ReLU is applied before the final stage.

## Training objective and shapes

`qg_closure/ml/training.py::train` reshapes consecutive data into nonoverlapping arrays of shape `(window_count, length+1, 2, 64, 33)`, splits 80/20 via TensorFlow datasets, and batches four windows.

For each batch:

- initialize all rollouts from the observed state at window index 0;
- generate `n_samples` trajectories (`4` stochastic, `1` deterministic);
- transform predicted and observed `qh` to physical `q` and standardize them;
- score every predicted lead time against observed indices `1:`;
- average over lead time and batch, then backpropagate through the entire rollout.

`qg_closure/analysis/scores.py::online_energy_score` implements the unbiased ensemble energy score. Its pairwise-spread term includes `S/(S-1)` after averaging all ordered pairs, equivalent to the coefficient in Eq. 9. `online_l2` is the deterministic Euclidean norm, not its square.

AdamW uses global gradient clipping at norm 1 and a per-curriculum-phase cosine schedule: initial learning rate `1e-5`, warm-up target `1e-3` over 10 steps, and cosine decay across that phase's steps. Optimizer state is carried between phases while the iteration counter and schedule are reset.

## Evaluation paths

- `weather_runs.py`: 50 validation starts separated by 360 coarse steps; 30-day rollouts sampled daily; 20 members for stochastic, one otherwise.
- `energy_score_vs_time.py`: ensemble energy score for stochastic predictions and Euclidean error for deterministic/no-closure predictions.
- `long_runs.py`: one 100-year simulation for each closure/window combination, saving every 30 days and flagging NaNs as instability.
- `analysis/diagnostics.py`: derives layer spectra from streamfunction and computes radial isotropic bins; height averaging weights by `H_1` and `H_2`.
- `spectrum_errors.py`: averages spectra in time and computes mean squared log-spectrum mismatch below two-thirds of the maximum resolved zonal wavenumber.

## Useful trace patterns

- “Where is paper Eq. 11?” -> `scripts/train.py::param_func` plus `Model._evolve_one_step_stateless`.
- “Where is Eq. 9?” -> `analysis/scores.py::energy` and `online_energy_score`.
- “What makes training online?” -> `training.py::trajectory`, `samples`, and `online_loss`, because gradients pass through `m_coarse.integrate` for `length` steps.
- “Why is it Markovian?” -> `param_func` consumes current `qh` and fresh noise; `Mh` and `Rh` are not used as inputs to the CNN.
- “Where is physics retained?” -> the neural increment augments rather than replaces `QGDynamicsWithFourierSmoothing`, unless `no_physics` is manually enabled.
- “Where do figures come from?” -> trace the figure script's input pickle/array back through the matching evaluation script.
