"""Online training backend for Equinox Fourier neural operators."""

from __future__ import annotations

import os
import pickle

import equinox as eqx
import jax
import jax.numpy as jnp
import keras as k
import numpy as np
import optax

from qg_closure.analysis.scores import online_energy_score, online_l2
from qg_closure.ml.fno import save_fno
from qg_closure.precision import NP_COMPLEX_DTYPE


def _phase_learning_rate(step, decay_steps):
    """Match the CNN's warmup plus cosine schedule within one phase."""
    step = jnp.asarray(step, dtype=jnp.float32)
    initial = jnp.asarray(1e-5, dtype=jnp.float32)
    target = jnp.asarray(1e-3, dtype=jnp.float32)
    warmup_steps = jnp.asarray(10.0, dtype=jnp.float32)
    warmup = initial + (target - initial) * jnp.minimum(step / warmup_steps, 1.0)
    decay_step = jnp.clip(step - warmup_steps, 0.0, float(decay_steps))
    cosine = 0.5 * (1.0 + jnp.cos(jnp.pi * decay_step / float(decay_steps)))
    decayed = target * ((1.0 - 1e-5) * cosine + 1e-5)
    return jnp.where(step < warmup_steps, warmup, decayed)


def _reset_adam_count(optimizer_state):
    """Reset phase-local Adam iteration while retaining its moments."""
    if optimizer_state is None:
        return None
    state = list(optimizer_state)
    adam_state = state[1]
    if not hasattr(adam_state, "count") or not hasattr(adam_state, "_replace"):
        raise TypeError("Unexpected Optax Adam state; cannot reset phase counter")
    state[1] = adam_state._replace(count=jnp.zeros_like(adam_state.count))
    return tuple(state)


def _unreplicate(tree):
    """Remove the leading device axis from a replicated pytree."""
    return jax.tree.map(
        lambda value: value[0] if eqx.is_array(value) else value,
        tree,
    )


def train_fno(
    model,
    length,
    m_coarse,
    data_dir,
    model_dir,
    *,
    loss_fn="l2",
    filter=None,
    subsample=1,
    skip=1,
    epochs=5,
    n_samples=1,
    data_file="training_data.npy",
    optimizer_state=None,
    variant=None,
):
    """Online learning at one curriculum length using Equinox and Optax."""
    X = np.load(data_dir / data_file).astype(NP_COMPLEX_DTYPE, copy=False)
    max_data_snapshots = int(os.environ.get("QG_MAX_DATA_SNAPSHOTS", "0"))
    if max_data_snapshots > 0:
        X = X[:max_data_snapshots]
    X = X[::subsample]
    X = X[: X.shape[0] // (length + 1) * (length + 1)]
    if X.shape[0] == 0:
        raise ValueError(
            f"Not enough snapshots for window length {length}; "
            "increase QG_MAX_DATA_SNAPSHOTS"
        )
    X = X.reshape((-1, length + 1) + X.shape[-3:])
    if filter is not None:
        X *= filter

    import tensorflow as tf

    tf.config.experimental.set_visible_devices([], "GPU")
    tf.random.set_seed(1234)
    dataset = tf.data.Dataset.from_tensor_slices((X,))
    del X
    dataset = dataset.shuffle(buffer_size=dataset.cardinality())
    train_dataset, test_dataset = k.utils.split_dataset(dataset, right_size=0.2)
    train_dataset = train_dataset.batch(4, drop_remainder=True)
    test_dataset = test_dataset.batch(4, drop_remainder=True)

    with open(model_dir / "Xscaler.pkl", "rb") as file:
        Xscaler = pickle.load(file)

    def trajectory(qh, random_key, current_model):
        zeros = jnp.zeros_like(qh)
        state = (
            qh,
            zeros,
            zeros,
            random_key,
            0,
            zeros,
            current_model,
            (),
            zeros,
            None,
            None,
        )
        _, result = m_coarse.integrate(state, length)
        return result[0]

    def batch_trajectory(batched_qh, random_key, current_model):
        return jax.vmap(trajectory, in_axes=(0, None, None))(
            batched_qh, random_key, current_model
        )

    def samples(batched_qh, random_key, current_model):
        repeated = jnp.tile(batched_qh, reps=(n_samples, 1, 1, 1, 1))
        random_keys = jax.random.split(random_key, n_samples)
        return jax.vmap(batch_trajectory, in_axes=(0, 0, None))(
            repeated, random_keys, current_model
        )

    def online_loss(current_model, values, key):
        predicted = samples(values[:, 0], key, current_model)
        truth_real = Xscaler.standardise(jnp.fft.irfft2(values))
        predicted_real = Xscaler.standardise(jnp.fft.irfft2(predicted))
        if loss_fn == "energy":
            return online_energy_score(
                truth_real[:, 1:], predicted_real
            ).mean()
        if loss_fn == "l2":
            return online_l2(truth_real[:, 1:], predicted_real).mean()
        raise ValueError(f"Loss function not recognised: {loss_fn}")

    steps_per_epoch = train_dataset.cardinality().numpy() // skip
    max_train_batches = int(os.environ.get("QG_MAX_TRAIN_BATCHES", "0"))
    if max_train_batches > 0:
        steps_per_epoch = min(steps_per_epoch, max_train_batches)
    if steps_per_epoch < 1:
        raise ValueError(
            "Training dataset has no complete batches; increase "
            "QG_MAX_DATA_SNAPSHOTS or reduce the window length"
        )
    print(f"Steps in epoch: {steps_per_epoch}")
    if steps_per_epoch < 10:
        print("Warning: fewer than 10 training batches in this phase.")

    # Keras AdamW defaults to weight_decay=0.004. Scaling is applied after
    # this transform so the phase learning-rate schedule also scales decay.
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.scale_by_adam(),
        optax.add_decayed_weights(0.004),
    )
    filtered_model = eqx.filter(model, eqx.is_inexact_array)
    if optimizer_state is None:
        optimizer_state = optimizer.init(filtered_model)
    else:
        optimizer_state = _reset_adam_count(optimizer_state)

    loss_and_grad = eqx.filter_value_and_grad(online_loss)

    requested_devices = int(os.environ.get("QG_NUM_GPUS", "1"))
    if requested_devices < 1:
        raise ValueError("QG_NUM_GPUS must be positive")
    if jax.local_device_count() != requested_devices:
        raise RuntimeError(
            f"QG_NUM_GPUS={requested_devices}, but JAX found "
            f"{jax.local_device_count()} local devices"
        )
    devices = jax.local_devices()[:requested_devices]
    use_data_parallel = requested_devices > 1
    global_batch_size = int(train_dataset.element_spec[0].shape[0])
    if global_batch_size % requested_devices:
        raise ValueError(
            f"Global batch size {global_batch_size} must be divisible by "
            f"QG_NUM_GPUS={requested_devices}"
        )
    print(
        f"FNO data parallelism: {requested_devices} device(s), global batch "
        f"{global_batch_size}, per-device batch "
        f"{global_batch_size // requested_devices}"
    )

    @eqx.filter_jit
    def train_step(current_model, current_optimizer_state, values, key, step):
        loss, grads = loss_and_grad(current_model, values, key)
        updates, current_optimizer_state = optimizer.update(
            grads,
            current_optimizer_state,
            eqx.filter(current_model, eqx.is_inexact_array),
        )
        learning_rate = _phase_learning_rate(step, steps_per_epoch)
        updates = jax.tree.map(
            lambda update: None if update is None else -learning_rate * update,
            updates,
        )
        current_model = eqx.apply_updates(current_model, updates)
        return loss, current_model, current_optimizer_state

    @eqx.filter_jit
    def eval_step(current_model, values, key):
        return online_loss(current_model, values, key)

    if use_data_parallel:
        axis_name = "qg_data_parallel"

        @eqx.filter_pmap(
            in_axes=(0, 0, 0, 0, None),
            axis_name=axis_name,
            devices=devices,
        )
        def parallel_train_step(
            current_model, current_optimizer_state, values, key, step
        ):
            loss, grads = loss_and_grad(current_model, values, key)
            loss = jax.lax.pmean(loss, axis_name)
            grads = jax.tree.map(
                lambda value: (
                    jax.lax.pmean(value, axis_name)
                    if eqx.is_array(value) else value
                ),
                grads,
            )
            updates, current_optimizer_state = optimizer.update(
                grads,
                current_optimizer_state,
                eqx.filter(current_model, eqx.is_inexact_array),
            )
            learning_rate = _phase_learning_rate(step, steps_per_epoch)
            updates = jax.tree.map(
                lambda update: (
                    None if update is None else -learning_rate * update
                ),
                updates,
            )
            current_model = eqx.apply_updates(current_model, updates)
            return loss, current_model, current_optimizer_state

        @eqx.filter_pmap(
            in_axes=(0, 0, 0),
            axis_name=axis_name,
            devices=devices,
        )
        def parallel_eval_step(current_model, values, key):
            loss = online_loss(current_model, values, key)
            return jax.lax.pmean(loss, axis_name)

        replicated_model = jax.device_put_replicated(model, devices)
        replicated_optimizer_state = jax.device_put_replicated(
            optimizer_state, devices
        )

    key_train = jax.random.PRNGKey(2)
    batch_loss = []
    epoch_loss = []
    batch_test_loss = []
    epoch_test_loss = []
    log_every = max(1, int(os.environ.get("QG_LOG_EVERY", "50")))

    phase_step = 0
    for epoch in range(epochs):
        train_dataset = train_dataset.shuffle(
            buffer_size=train_dataset.cardinality()
        )
        for step, data in enumerate(train_dataset.take(steps_per_epoch)):
            _, key_train = jax.random.split(key_train)
            values = np.asarray(data[0], dtype=NP_COMPLEX_DTYPE)
            if use_data_parallel:
                sharded_values = values.reshape(
                    requested_devices,
                    global_batch_size // requested_devices,
                    *values.shape[1:],
                )
                device_keys = jax.random.split(key_train, requested_devices)
                losses, replicated_model, replicated_optimizer_state = (
                    parallel_train_step(
                        replicated_model,
                        replicated_optimizer_state,
                        sharded_values,
                        device_keys,
                        jnp.asarray(phase_step, dtype=jnp.int32),
                    )
                )
                loss = losses[0]
            else:
                loss, model, optimizer_state = train_step(
                    model,
                    optimizer_state,
                    values,
                    key_train,
                    jnp.asarray(phase_step, dtype=jnp.int32),
                )
            phase_step += 1
            batch_loss.append(loss)
            if step % log_every == 0:
                print(
                    f"Training loss at step {step} of epoch {epoch}: "
                    f"{float(jax.device_get(loss)):.6f}"
                )

        epoch_loss_value = float(jax.device_get(loss))
        print(
            f"Training loss at end of epoch {epoch}: "
            f"{epoch_loss_value:.6f}"
        )
        epoch_loss.append(loss)

        test_steps = test_dataset.cardinality().numpy() // skip
        max_test_batches = int(os.environ.get("QG_MAX_TEST_BATCHES", "0"))
        if max_test_batches > 0:
            test_steps = min(test_steps, max_test_batches)
        if test_steps < 1:
            raise ValueError(
                "Validation dataset has no complete batches; increase "
                "QG_MAX_DATA_SNAPSHOTS"
            )
        current_test_losses = []
        for data in test_dataset.take(test_steps):
            _, key_train, key_test = jax.random.split(key_train, 3)
            values = np.asarray(data[0], dtype=NP_COMPLEX_DTYPE)
            if use_data_parallel:
                sharded_values = values.reshape(
                    requested_devices,
                    global_batch_size // requested_devices,
                    *values.shape[1:],
                )
                device_keys = jax.random.split(key_test, requested_devices)
                test_loss = parallel_eval_step(
                    replicated_model, sharded_values, device_keys
                )[0]
            else:
                test_loss = eval_step(model, values, key_test)
            current_test_losses.append(test_loss)
            batch_test_loss.append(test_loss)
        mean_test_loss = jnp.mean(jnp.asarray(current_test_losses))
        epoch_test_loss.append(mean_test_loss)
        print(
            f"Test loss at end of epoch {epoch}: "
            f"{float(jax.device_get(mean_test_loss)):.6f}"
        )

    if use_data_parallel:
        model = _unreplicate(replicated_model)
        optimizer_state = _unreplicate(replicated_optimizer_state)

    checkpoint = model_dir / f"model_l{length}.eqx"
    save_fno(model, checkpoint, variant=variant)
    with open(model_dir / f"opt_state_l{length}.pkl", "wb") as file:
        pickle.dump(jax.device_get(optimizer_state), file)

    return (
        model,
        jnp.asarray(batch_loss),
        jnp.asarray(epoch_loss),
        jnp.asarray(batch_test_loss),
        jnp.asarray(epoch_test_loss),
        optimizer_state,
    )
