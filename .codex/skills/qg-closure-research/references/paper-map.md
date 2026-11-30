# Paper map

Prepared for repository commit `cf3d3e9272f8de536fd5de9ac2229589cb284fec`.

## Source documents

- Main article: search the repo or parent directory for a PDF whose title begins *Stochasticity and probabilistic trajectory scoring are essential for data-driven closures of chaotic systems* (PNAS 123(35), e2609143123, 2026).
- Supporting information: search for `pnas.2609143123.sapp.pdf`.

Use the main article for the conceptual argument, formal propositions, figures 1-7, and reported results. Use the SI for proofs, the general pointwise-loss result, QG equations, numerical parameters, architecture, data generation, and training details.

## Conceptual structure

The paper separates three choices that must not be conflated:

1. **Memory**: which information conditions the closure (instantaneous state, history, tendencies, or latent variables).
2. **Stochasticity**: whether the closure gives a nondegenerate conditional distribution rather than one point prediction.
3. **Trajectory-based calibration**: whether parameters are optimized through finite model rollouts rather than a one-step target.

This implementation uses a state-only, temporally Markovian CNN. It adds stochasticity through an independent Gaussian field and addresses missing-memory effects indirectly by training through multistep trajectories.

## Core equations and results

- Eqs. 1-6 formulate the closure problem: the coarse model advances as `x_tilde[n+1] = Phi_bar(x_tilde[n]) + m_tilde[n]`.
- Eq. 7 is the target conditional law of future coarse trajectories.
- Eqs. 8-9 define the energy score and its finite-ensemble unbiased estimator. The first term measures ensemble-to-observation distance; the second rewards ensemble spread.
- Eq. 10 averages the score over all lead times in nonoverlapping windows of length `w`. `w=1` is the paper's offline/one-step case.
- Eq. 11 defines the generative closure `m_tilde[n] = G_theta(x_tilde[n], xi[n])`; removing `xi` gives the deterministic case.
- Proposition 1 gives the long-lead MSE bias-variance decomposition. Once the target decorrelates from its initial state, MSE favors a climatological mean and directly penalizes predictive variance.
- The SI generalizes the collapse to pointwise discrepancy losses. If the climatological risk has a unique minimizer, the long-lead optimum is a Dirac measure at that minimizer; for metric losses it is the corresponding Frechet median.
- Proposition 2 shows that a strictly proper score instead makes the parameter-dependent long-lead objective a divergence between the model predictive law and the invariant measure. Its optimum retains the correct distribution rather than collapsing spread.
- Eq. 12 defines the log-spectrum error `Delta_E`, integrated to a two-thirds-wavenumber cutoff.

## Numerical experiment

- Two-layer Phillips QG turbulence on a doubly periodic 1000 km square.
- Fine grid/time step: 1024 x 1024, 15 min. Coarse grid/time step: 64 x 64, 2 h.
- State: the two physical-space coarse PV-anomaly fields.
- Fine data: 100-year initial spin-up, 100 years for training, and an independent 100 years for validation/evaluation; samples are saved every 2 h.
- Closure: fully convolutional CNN with periodic padding, width-5 kernels, batch normalization, ReLU hidden activations, and multidepth two-channel readouts summed at the output. The SI reports 622,488 trainable parameters.
- Stochastic input: a standard Gaussian field with the same two-layer spatial shape as the resolved state; it is concatenated with state channels.
- Structural constraints: zero Fourier mode removed and a high-pass filter proportional to squared wavenumber applied to the predicted model-error increment.
- Training: AdamW, cosine decay with warm-up, batch size 4, ensemble size 4 for stochastic training, one epoch at each of 29 progressively longer windows from 1 to 1200 coarse steps (2 h to 100 d).
- Forecast evaluation: 50 initial conditions, 20 stochastic ensemble members, lead times from 1 to 30 days.
- Climate evaluation: 100-year free runs and depth-averaged isotropic kinetic-energy spectra.

## Reported conclusions

- One-step/offline deterministic and stochastic state-only closures are unstable in the long free runs.
- Longer trajectory windows improve stochastic forecast skill until performance plateaus on the scale of several weeks.
- Deterministic closures show an intermediate optimum near 24 days, then degrade as longer pointwise training increasingly suppresses variability.
- Stochastic closures continue improving before a broad long-window plateau.
- Best reported spectrum errors are approximately `2.29e-1` without closure, `5.60e-2` deterministic, and `3.67e-3` stochastic.
- The best deterministic model remains too smooth and loses small-scale energy; the stochastic model matches the spectrum much more closely and retains realistic flow variability.

## Interpretation guardrails

- The paper does not say randomness alone solves closure. Short-window stochastic models can still be unstable; stochasticity and trajectory-based calibration are jointly important.
- Online training does not add an explicit memory state. It tunes a Markovian approximation against multistep behavior.
- The paper's theorem concerns asymptotic pressure from long-lead terms. Finite-window optima also reflect optimization, sample size, model class, and numerical stability.
- Spectral penalties may reduce visible spectrum error but remain pointwise if applied to one realized forecast and target; they do not by themselves remove the long-lead degeneracy.
