"""Script to train various parameterisations.

To train different closure models, modify the loss_fn variable:
    - loss_fn='energy' → trains stochastic model (saved to models/stochastic/)
    - loss_fn='l2' → trains deterministic model (saved to models/deterministic/)

After training, run evaluate scripts (weather_runs.py, spectrum_errors.py, 
long_term_eval.py) to generate evaluation outputs.
"""

from qg_closure.config import DATA_DIR, FIGURE_DIR, MODEL_DIR
from qg_closure.pipeline_config import WINDOW_LENGTHS, COARSE_RESOLUTION
from qg_closure.ml.closures import CLOSURE_VARIANTS
from qg_closure.utils import Scaler_np, scaler_numpy_to_jax
from qg_closure.utils import coarsen_model, compute_m_filter
from qg_closure.ml.nn import JamesNet
from qg_closure.ml.training import train
from qg_closure.precision import (
    ENABLE_X64,
    MIXED_PRECISION,
    NP_COMPLEX_DTYPE,
    NP_REAL_DTYPE,
    REAL_DTYPE,
)
from qg_closure.core.timesteppers import AB3
import jax
import copy
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from time import time
from pathlib import Path
from qg_closure.core.model import Model
jnp = jax.numpy
plt.ioff()


# Admin
skip = 1
loss_fn = os.environ.get("QG_LOSS_FN", "energy")
no_physics = False

# Map loss function to the legacy CNN model unless an explicit variant is set.
loss_fn_to_model = {'energy': 'stochastic', 'l2': 'deterministic'}
if loss_fn not in loss_fn_to_model:
    raise ValueError(f"Unknown loss_fn: {loss_fn}. Must be 'energy' or 'l2'.")

model_name = os.environ.get("QG_MODEL_VARIANT", loss_fn_to_model[loss_fn])
if model_name not in CLOSURE_VARIANTS or model_name == "no_closure":
    raise ValueError(
        f"Unknown trainable QG_MODEL_VARIANT: {model_name}. Expected one of "
        f"{sorted(set(CLOSURE_VARIANTS) - {'no_closure'})}"
    )
closure_config = CLOSURE_VARIANTS[model_name]
if closure_config["loss_fn"] != loss_fn:
    raise ValueError(
        f"{model_name} requires QG_LOSS_FN={closure_config['loss_fn']}, "
        f"got {loss_fn}"
    )
architecture = closure_config["architecture"]
is_deterministic = closure_config['is_deterministic']
mode = "deterministic" if is_deterministic else "stochastic"
n_samples = 1 if is_deterministic else int(
    os.environ.get("QG_TRAIN_SAMPLES", "4")
)
if not is_deterministic and n_samples < 2:
    raise ValueError("QG_TRAIN_SAMPLES must be at least 2 for the energy score")
# q (deterministic) or q, eta (stochastic)
input_channels_1 = 2 if is_deterministic else 4

print(f"Mode: {mode}, Model name: {model_name}, architecture: {architecture}")
print(f"Training lengths (timesteps): {WINDOW_LENGTHS}")
print(f"Precision: x64={ENABLE_X64}, mixed_bfloat16={MIXED_PRECISION}")


data_dir = DATA_DIR / "nx1024"
data_file = "training_data.npy"
X = np.load(data_dir / data_file).astype(NP_COMPLEX_DTYPE, copy=False)
max_data_snapshots = int(os.environ.get("QG_MAX_DATA_SNAPSHOTS", "0"))
if max_data_snapshots > 0:
    X = X[:max_data_snapshots]
model_dir = MODEL_DIR / model_name
fig_dir = FIGURE_DIR / model_name
if not Path(model_dir).exists():
    Path(model_dir).mkdir(parents=True)
if not Path(fig_dir).exists():
    Path(fig_dir).mkdir(parents=True)


# Options
coarse_n_x = COARSE_RESOLUTION
coarse_ssd = True

if architecture == "cnn":
    nn_1 = JamesNet(
        (input_channels_1, coarse_n_x, coarse_n_x),
        2,
        batch_normalisation=True,
        hidden_layers=6,
        kernel_size=5,
    )
elif architecture == "fno":
    from qg_closure.ml.fno import (
        FNO2d,
        apply_fno,
        real_parameter_count,
        zero_fno,
    )
    from qg_closure.ml.training_fno import train_fno

    nn_1 = FNO2d(
        input_channels_1,
        2,
        width=closure_config.get("fno_width", 12),
        modes_x=closure_config.get("fno_modes_x", 16),
        modes_y=closure_config.get("fno_modes_y", 16),
        n_blocks=closure_config.get("fno_n_blocks", 4),
        projection_width=closure_config.get("fno_projection_width", 32),
        local_kernel_size=closure_config.get("fno_local_kernel_size", 0),
        mixed_precision=closure_config.get(
            "fno_mixed_precision", MIXED_PRECISION
        ),
        key=jax.random.PRNGKey(1),
    )
    print(f"FNO real parameter count: {real_parameter_count(nn_1):,}")
else:
    raise ValueError(f"Unsupported architecture: {architecture}")
nn_2 = None

# Used only by the long-horizon GPU memory probe.  A zero closure keeps the
# otherwise untrained 360-step trajectory dynamically stable while preserving
# the full neural forward/backward graph and its memory requirement.
if os.environ.get("QG_ZERO_INIT_CLOSURE", "0") == "1":
    if architecture == "cnn":
        nn_1.set_weights(
            [np.zeros_like(weight) for weight in nn_1.get_weights()]
        )
    else:
        nn_1 = zero_fno(nn_1)
    print("Closure weights zero-initialized for the GPU memory probe.")

m = Model.load(data_dir / "m.pkl")
m_coarse = coarsen_model(m, factor=m.grid.n_x // coarse_n_x)

filter = np.array(m_coarse.mechanisms['spectral_filter'].exp_filter).copy()

if not coarse_ssd:
    del m_coarse.mechanisms['spectral_filter']
if no_physics:
    del m_coarse.mechanisms['QG']

# Adjust time step size to maintain CFL condition when coarsening
coarse_timestepper = AB3(m_coarse.timestepper.dt * m.grid.n_x // coarse_n_x)
print(f"Fine dt: {m.timestepper.dt}.")
print(f"coarse dt: {coarse_timestepper.dt}")
m_coarse.timestepper = coarse_timestepper


# Filter data
X *= filter


def irfft2_chunked(X, chunk=256):
    irfft2 = np.zeros(
        X.shape[:-3] + X.shape[-3: -1] + (X.shape[-2], ),
        dtype=NP_REAL_DTYPE,
    )
    for i in range(int(np.ceil(X.shape[0] / chunk))):
        irfft2[i * chunk: (i + 1) * chunk] = np.fft.irfft2(
            X[i * chunk: (i + 1) * chunk]).astype(
                NP_REAL_DTYPE, copy=False)
    return irfft2


# Rescaling data for NN (N.B.: applied in physical space, not Fourier)

Xscaler = Scaler_np(irfft2_chunked(X), avoid_nan=True)
del X

Xscaler.mean[:] = 0.
Xscaler.std[:] = Xscaler.std.mean(axis=(1, 2))[:, None, None]

Mscaler = copy.deepcopy(Xscaler)
Mscaler.std /= 100.

Rscaler = copy.deepcopy(Xscaler)
Rscaler.std /= 1000.

Xscaler = scaler_numpy_to_jax(Xscaler)
Mscaler = scaler_numpy_to_jax(Mscaler)
Rscaler = scaler_numpy_to_jax(Rscaler)

with open(model_dir / "Xscaler.pkl", "wb") as file:
    pickle.dump(Xscaler, file)

with open(model_dir / "Mscaler.pkl", "wb") as file:
    pickle.dump(Mscaler, file)

with open(model_dir / "Rscaler.pkl", "wb") as file:
    pickle.dump(Rscaler, file)


# High pass filter for parameterisation.
M_filter = compute_m_filter(m_coarse.grid, coarse_n_x)


def apply_closure(trainable_variables, non_trainable_variables, inputs):
    if architecture == "fno":
        return apply_fno(trainable_variables, inputs), non_trainable_variables
    return nn_1.stateless_call(
        trainable_variables, non_trainable_variables, inputs
    )


if mode == 'deterministic':
    def param_func(
            trainable_variables, non_trainable_variables,
            qh, Mh, Rh, key):
        q = jnp.fft.irfft2(qh)
        outputs, updated_non_trainable_variables = apply_closure(
            trainable_variables, non_trainable_variables,
            Xscaler.standardise(q)[None])
        tM = Mscaler.invert_standardisation(
            outputs.astype(REAL_DTYPE))[0]
        Mh = jnp.fft.rfft2(tM)
        Mh = Mh.at[:, 0, 0].set(0.)
        Mh *= M_filter
        return Mh, updated_non_trainable_variables

elif mode == 'stochastic':
    def param_func(
            trainable_variables, non_trainable_variables,
            qh, Mh, Rh, key):
        q = jnp.fft.irfft2(qh)
        eta = jax.random.normal(key, q.shape)
        outputs, updated_non_trainable_variables = apply_closure(
            trainable_variables, non_trainable_variables,
            jnp.concatenate(
                (Xscaler.standardise(q), eta),
                axis=0)[None])
        tM = Mscaler.invert_standardisation(
            outputs.astype(REAL_DTYPE))[0]
        Mh = jnp.fft.rfft2(tM)
        Mh = Mh.at[:, 0, 0].set(0.)
        Mh *= M_filter
        return Mh, updated_non_trainable_variables


m_coarse.param_func = param_func


# Perform sequential online training
log_file = model_dir / "log.csv"
log = pd.DataFrame({'length': [], 'loss': [], 'val_loss': []})


def append_to_log(log):
    log = pd.concat((log, pd.DataFrame(
        {'length': i, 'loss': epoch_loss, 'val_loss': epoch_test_loss})),
        ignore_index=True)
    log.index.name = 'epoch'
    log.to_csv(log_file)
    return log


batch_loss_ = []
epoch_loss_ = []
batch_test_loss_ = []
epoch_test_loss_ = []

t0 = time()
optimizer = None
for i in WINDOW_LENGTHS:
    print(f"Now training with length {i * (int(m_coarse.timestepper.dt // 3600))} hours.")  # noqa
    ti = time()
    if architecture == "fno":
        (nn_1, batch_loss, epoch_loss, batch_test_loss, epoch_test_loss,
         optimizer) = train_fno(
            nn_1, i, m_coarse, data_dir, model_dir, loss_fn=loss_fn,
            filter=filter,
            subsample=1,
            epochs=1,
            n_samples=n_samples,
            data_file=data_file,
            skip=skip,
            optimizer_state=optimizer,
            variant=model_name,
        )
    else:
        (nn_1, nn_2, batch_loss, epoch_loss, batch_test_loss,
         epoch_test_loss, optimizer) = train(
            nn_1, nn_2, i, m_coarse, data_dir, model_dir,
            loss_fn=loss_fn,
            filter=filter,
            subsample=1,
            epochs=1,
            n_samples=n_samples,
            data_file=data_file,
            lrs=True,
            skip=skip,
            optimizer=optimizer)
    batch_loss_.append(batch_loss)
    epoch_loss_.append(epoch_loss)
    if np.isnan(batch_loss).any():
        break
    batch_test_loss_.append(batch_test_loss)
    epoch_test_loss_.append(epoch_test_loss)
    print(f"Training phase took {time() - ti:.0f} seconds")
    log = append_to_log(log)
    jnp.save(model_dir / "batch_loss.npy", jnp.concatenate(batch_loss_))
    jnp.save(model_dir / "epoch_loss.npy", jnp.concatenate(epoch_loss_))
    jnp.save(model_dir / "batch_test_loss.npy",
             jnp.concatenate(batch_test_loss_))
    jnp.save(model_dir / "epoch_test_loss.npy",
             jnp.concatenate(epoch_test_loss_))
print(f"Total training time: {time() - t0:.0f} seconds")


plt.figure()
plt.plot(jnp.concatenate(batch_loss_))
plt.yscale('log')
plt.savefig(fig_dir / "loss_batch.png", dpi=576)
plt.close()

plt.figure()
plt.plot(jnp.concatenate(batch_test_loss_))
plt.yscale('log')
plt.savefig(fig_dir / "loss_batch_test.png", dpi=576)
plt.close()

plt.figure()
plt.plot(jnp.concatenate(epoch_loss_), 'k', label="Training loss")
plt.plot(jnp.concatenate(epoch_test_loss_), 'r', label="Test loss")
plt.yscale('log')
plt.xlabel('Epoch')
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig(fig_dir / "loss_train_test.png", dpi=576)
plt.close()
