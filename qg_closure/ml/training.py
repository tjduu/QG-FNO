"""Training procedures.
"""

from qg_closure.analysis.scores import online_energy_score, online_l2
from qg_closure.precision import (
    NP_COMPLEX_DTYPE,
    configure_keras_precision,
)
import jax
import os
import pickle
import numpy as np
os.environ["KERAS_BACKEND"] = "jax"
import keras as k  # noqa
configure_keras_precision(k)
jnp = jax.numpy


def train(nn_1, nn_2, length, m_coarse, data_dir, model_dir,
          loss_fn='l2', filter=None, subsample=1, skip=1,
          epochs=5, n_samples=1, lrs=False,
          data_file="training_data.npy", optimizer=None):
    """Online learning at a single window length.
    """

    trainable_variables = nn_1.trainable_variables.copy()
    non_trainable_variables = nn_1.non_trainable_variables.copy()
    if nn_2 is not None:
        aux_trainable_variables = nn_2.trainable_variables.copy()
        aux_non_trainable_variables = nn_2.non_trainable_variables.copy()
    else:
        aux_trainable_variables = []
        aux_non_trainable_variables = []

    X = np.load(data_dir / data_file).astype(NP_COMPLEX_DTYPE, copy=False)
    max_data_snapshots = int(os.environ.get("QG_MAX_DATA_SNAPSHOTS", "0"))
    if max_data_snapshots > 0:
        X = X[:max_data_snapshots]
    X = X[::subsample]
    X = X[:X.shape[0] // (length + 1) * (length + 1)]
    if X.shape[0] == 0:
        raise ValueError(
            f"Not enough snapshots for window length {length}; "
            "increase QG_MAX_DATA_SNAPSHOTS"
        )
    X = X.reshape((-1, length + 1) + X.shape[-3:])

    if filter is not None:
        X *= filter

    import tensorflow as tf  # noqa
    tf.config.experimental.set_visible_devices([], "GPU")  # noqa
    tf.random.set_seed(1234)
    test_fraction = 0.2
    dataset = tf.data.Dataset.from_tensor_slices((X, ))
    del X
    dataset = dataset.shuffle(buffer_size=dataset.cardinality())
    train_dataset, test_dataset = k.utils.split_dataset(
        dataset, right_size=test_fraction)
    batch_size = 4
    train_dataset = train_dataset.batch(batch_size, drop_remainder=True)
    test_dataset = test_dataset.batch(batch_size, drop_remainder=True)

    with open(model_dir / r"Xscaler.pkl", "rb") as file:
        Xscaler = pickle.load(file)

    def trajectory(qh, random_key,
                   trainable_variables, non_trainable_variables,
                   aux_trainable_variables, aux_non_trainable_variables):
        zeros = jnp.zeros_like(qh)
        state = (qh, zeros, zeros, random_key, 0,
                 zeros, trainable_variables, non_trainable_variables,
                 zeros, aux_trainable_variables, aux_non_trainable_variables)
        res = m_coarse.integrate(state, length)
        res = res[1]
        traj, updated_ntv, updated_aux_ntv = (
            res[0], res[7], res[-1])
        updated_ntv = [
            v.mean(axis=0) for v in updated_ntv]
        updated_aux_ntv = [
            v.mean(axis=0) for v in updated_aux_ntv]
        return traj, updated_ntv, updated_aux_ntv

    def batch_trajectory(batched_qh, random_key,
                         trainable_variables, non_trainable_variables,
                         aux_trainable_variables, aux_non_trainable_variables):
        traj, updated_ntv, updated_aux_ntv = jax.vmap(
            trajectory, in_axes=(0, None, None, None, None, None))(
                batched_qh, random_key, trainable_variables,
                non_trainable_variables,
                aux_trainable_variables, aux_non_trainable_variables)
        updated_ntv = [
            v.mean(axis=0) for v in updated_ntv]
        updated_aux_ntv = [
            v.mean(axis=0) for v in updated_aux_ntv]
        return traj, updated_ntv, updated_aux_ntv

    def double_batch_trajectory(batched_qh, random_key,
                                trainable_variables, non_trainable_variables,
                                aux_trainable_variables,
                                aux_non_trainable_variables):
        traj, updated_ntv, updated_aux_ntv = jax.vmap(
            batch_trajectory, in_axes=(0, 0, None, None, None, None))(
                batched_qh, random_key, trainable_variables,
                non_trainable_variables,
                aux_trainable_variables,
                aux_non_trainable_variables)
        updated_ntv = [
            v.mean(axis=0) for v in updated_ntv]
        updated_aux_ntv = [
            v.mean(axis=0) for v in updated_aux_ntv]
        return traj, updated_ntv, updated_aux_ntv

    def samples(batched_qh, random_key, trainable_variables,
                non_trainable_variables,
                aux_trainable_variables,
                aux_non_trainable_variables):
        repeated_batch_qh = jnp.tile(batched_qh, reps=(n_samples, 1, 1, 1, 1))
        random_keys = jax.random.split(random_key, n_samples)
        return double_batch_trajectory(
            repeated_batch_qh, random_keys, trainable_variables,
            non_trainable_variables,
            aux_trainable_variables,
            aux_non_trainable_variables)

    if loss_fn == 'energy':
        def online_loss(X, key, trainable_variables, non_trainable_variables,
                        aux_trainable_variables, aux_non_trainable_variables):
            pred_X, non_trainable_variables, aux_non_trainable_variables = samples(  # noqa
                X[:, 0], key, trainable_variables, non_trainable_variables,
                aux_trainable_variables, aux_non_trainable_variables)
            X_real = Xscaler.standardise(jnp.fft.irfft2(X))
            pred_X_real = Xscaler.standardise(jnp.fft.irfft2(pred_X))
            return (online_energy_score(X_real[:, 1:], pred_X_real).mean(),
                    non_trainable_variables, aux_non_trainable_variables)
    elif loss_fn == 'l2':
        def online_loss(X, key, trainable_variables, non_trainable_variables,
                        aux_trainable_variables, aux_non_trainable_variables):
            pred_X, non_trainable_variables, aux_non_trainable_variables = samples(  # noqa
                X[:, 0], key, trainable_variables, non_trainable_variables,
                aux_trainable_variables, aux_non_trainable_variables)
            X_real = Xscaler.standardise(jnp.fft.irfft2(X))
            pred_X_real = Xscaler.standardise(jnp.fft.irfft2(pred_X))
            return (online_l2(X_real[:, 1:], pred_X_real).mean(),
                    non_trainable_variables, aux_non_trainable_variables)
    else:
        raise ValueError("Loss function not recognised.")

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

    learning_rate_schedule = k.optimizers.schedules.CosineDecay(
        initial_learning_rate=1e-5,
        decay_steps=steps_per_epoch,
        alpha=1e-5,
        warmup_target=1e-3,
        warmup_steps=10
    )

    if optimizer is None:
        # Initialise an optimizer.
        optimizer = k.optimizers.AdamW(
            learning_rate=learning_rate_schedule, global_clipnorm=1.)
        optimizer.build(trainable_variables + aux_trainable_variables)
        optimizer_variables = optimizer.variables
    else:
        # Create a copy of existing optimiser but with adjusted learning rate
        # schedule and _iterations variable reset to zero.
        new_optimizer = k.optimizers.AdamW(
            learning_rate=learning_rate_schedule, global_clipnorm=1.)
        new_optimizer.build(trainable_variables + aux_trainable_variables)

        def update(variable, value): return variable.assign(value)

        _ = jax.tree.map(update, new_optimizer.variables, optimizer.variables)
        optimizer = new_optimizer
        optimizer_variables = optimizer.variables
        optimizer.variables[0].assign(0)

    state = (trainable_variables, non_trainable_variables, optimizer_variables,
             aux_trainable_variables, aux_non_trainable_variables)

    def compute_loss_and_updates(trainable_variables, non_trainable_variables,
                                 x, key, aux_trainable_variables,
                                 aux_non_trainable_variables):
        loss, non_trainable_variables, aux_non_trainable_variables = online_loss(  # noqa
            x, key, trainable_variables, non_trainable_variables,
            aux_trainable_variables, aux_non_trainable_variables)
        return loss, (non_trainable_variables, aux_non_trainable_variables)

    grad_fn = jax.value_and_grad(
        compute_loss_and_updates, has_aux=True, argnums=(0, -2))

    @jax.jit
    def train_step(state, x, key):
        (trainable_variables, non_trainable_variables, optimizer_variables,
         aux_trainable_variables, aux_non_trainable_variables) = state
        (loss, (non_trainable_variables, aux_non_trainable_variables)
         ), (grads, aux_grads) = grad_fn(
            trainable_variables, non_trainable_variables, x, key,
            aux_trainable_variables, aux_non_trainable_variables)
        combined_trainable_variables, optimizer_variables = optimizer.stateless_apply(  # noqa
            optimizer_variables, grads + aux_grads,
            trainable_variables + aux_trainable_variables)
        trainable_variables = combined_trainable_variables[
            :len(trainable_variables)]
        aux_trainable_variables = combined_trainable_variables[
            len(trainable_variables):]
        return loss, (trainable_variables, non_trainable_variables,
                      optimizer_variables,
                      aux_trainable_variables, aux_non_trainable_variables)

    @jax.jit
    def eval_step(state, x, key):
        (trainable_variables, non_trainable_variables, optimizer_variables,
         aux_trainable_variables, aux_non_trainable_variables) = state
        loss, _, _ = online_loss(
            x, key, trainable_variables, non_trainable_variables,
            aux_trainable_variables, aux_non_trainable_variables)
        return loss

    def organise_variables(trainable_variables, non_trainable_variables):
        weights = []
        trainable_counter = 0
        non_trainable_counter = 0
        for i in range(len(nn_1.weights)):
            if nn_1.weights[i].trainable:
                weights.append(trainable_variables[trainable_counter])
                trainable_counter += 1
            else:
                weights.append(non_trainable_variables[non_trainable_counter])
                non_trainable_counter += 1
        return weights

    key_train = jax.random.PRNGKey(2)

    batch_loss = []
    epoch_loss = []
    batch_test_loss = []
    epoch_test_loss = []
    log_every = max(1, int(os.environ.get("QG_LOG_EVERY", "50")))

    for epoch in range(epochs):
        train_dataset = train_dataset.shuffle(
            buffer_size=train_dataset.cardinality())
        train_dataset_sub = train_dataset.take(steps_per_epoch)
        for step, data in enumerate(train_dataset_sub):
            _, key_train = jax.random.split(key_train)
            data = np.asarray(data[0], dtype=NP_COMPLEX_DTYPE)
            loss, state = train_step(state, data, key_train)
            batch_loss.append(loss)
            if step % log_every == 0:
                print(f"Training loss at step {step} of epoch {epoch}: "
                      + f"{float(jax.device_get(loss)):.6f}")

        # Keep functional parameters on the accelerator throughout the epoch.
        # Synchronize Keras objects only when a checkpoint will be saved.
        nn_1.set_weights(jax.device_get(organise_variables(
            state[0], state[1])))
        if nn_2 is not None:
            nn_2.set_weights(jax.device_get(organise_variables(
                state[-2], state[-1])))
        epoch_loss_value = float(jax.device_get(loss))
        print(f"Training loss at end of epoch {epoch}: {epoch_loss_value:.6f}")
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
        test_dataset_sub = test_dataset.take(test_steps)
        test_losses_in_current_epoch = []
        for step, data in enumerate(test_dataset_sub):
            _, key_train, key_test = jax.random.split(key_train, 3)
            data = np.asarray(data[0], dtype=NP_COMPLEX_DTYPE)
            test_loss = eval_step(state, data, key_test)
            test_losses_in_current_epoch.append(test_loss)
            batch_test_loss.append(test_loss)
        epoch_test_loss.append(
            jnp.mean(jnp.array(test_losses_in_current_epoch)))
        print(f"Test loss at end of epoch {epoch}:"
              + f" {float(epoch_test_loss[-1]):.6f}")

    # Assign current optimizer variables to optimizer object before finishing.
    def update(variable, value): return variable.assign(value)

    _ = jax.tree.map(update, optimizer.variables, state[2])
    with open(model_dir / f"opt_vars_l{length}.pkl", "wb") as file:
        pickle.dump(state[2], file)

    nn_1.save(model_dir / f"nn_1_l{length}.keras")
    if nn_2 is not None:
        nn_2.save(model_dir / f"nn_2_l{length}.keras")
    return (nn_1, nn_2, jnp.array(batch_loss), jnp.array(epoch_loss),
            jnp.array(batch_test_loss), jnp.array(epoch_test_loss),
            optimizer)
