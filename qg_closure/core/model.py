"""QG model.
"""

import pickle
from pathlib import Path
import jax
from jax import jit
from jax.tree_util import register_pytree_node_class
jnp = jax.numpy
fft_lib = jnp.fft
jax.config.update("jax_enable_x64", True)


@register_pytree_node_class
class Model():
    """Object to collect together a grid, a timestepper, a set of
    mechanisms and stateless methods for evolution. Parameterisations can be
    employed, either Markovian or extended Markovian.
    """

    def __init__(self, grid, mechanisms, timestepper,
                 param_func=None, aux_func=None,
                 data_dir=None):
        self.grid = grid
        self.mechanisms = mechanisms
        self.timestepper = timestepper
        self.param_func = param_func
        self.aux_func = aux_func
        self.data_dir = data_dir
        if self.data_dir:
            self._create_data_dir()

    def tree_flatten(self):
        children = ()
        aux_data = {
            'grid': self.grid,
            'mechanisms': self.mechanisms,
            'timestepper': self.timestepper,
            'param_func': self.param_func,
            'aux_func': self.aux_func,
            'data_dir': self.data_dir}
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, **aux_data)

    def _create_data_dir(self):
        if not Path(self.data_dir).exists():
            Path(self.data_dir).mkdir(parents=True)

    def save(self):
        """Save Model instance.
        """
        with open(self.data_dir / "m.pkl", "wb") as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, file):
        """Load Model instance from file.
        """
        with open(file, "rb") as file_:
            return pickle.load(file_)

    @jit
    def _evolve_one_step_stateless(
            self, qh, rhs_m2, rhs_m1, random_key, tn,
            Mh, trainable_variables, non_trainable_variables,
            Rh, aux_trainable_variables, aux_non_trainable_variables):

        # Compute Mh
        if self.param_func:
            random_key, subkey = jax.random.split(random_key, 2)
            Mh, non_trainable_variables = self.param_func(
                trainable_variables, non_trainable_variables,
                qh, Mh, Rh, subkey)

        # Increment auxiliary variable
        if self.aux_func:
            random_key, subkey = jax.random.split(random_key, 2)
            Rh, aux_non_trainable_variables = self.aux_func(
                aux_trainable_variables, aux_non_trainable_variables,
                qh, Mh, Rh, subkey)

        # Do QG dynamics (except small-scale dissipation)
        for _, mechanism in self.mechanisms.items():
            if mechanism.solution_mode == 'custom':
                rhs = self.mechanisms['QG']._rhs(qh)
                qh = self.timestepper.step(
                    qh, rhs, rhs_m1, rhs_m2, tn)
                rhs_m2 = rhs_m1.copy()
                rhs_m1 = rhs.copy()

        # Add Mh
        if self.param_func:
            qh += Mh

        # Do ssd
        for _, mechanism in self.mechanisms.items():
            if mechanism.solution_mode == 'exact':
                qh = mechanism(qh)

        tn += 1
        return (qh, rhs_m2, rhs_m1, random_key, tn,
                Mh, trainable_variables, non_trainable_variables,
                Rh, aux_trainable_variables, aux_non_trainable_variables)

    @jit
    def evolve_one_step_stateless(self, i, inputs):
        return self._evolve_one_step_stateless(*inputs)

    def generate_integration_fn(self, n_steps, sample_rate=None, unroll=False):
        if sample_rate is None:
            sample_rate = n_steps

        @jax.checkpoint
        def integration_interval(state, _):
            outputs = jax.lax.fori_loop(
                0, sample_rate, self.evolve_one_step_stateless, state,
                unroll=unroll)
            return outputs, outputs

        def integrate(state):
            _, traj = jax.lax.scan(integration_interval, state,
                                   length=n_steps // sample_rate)
            return traj

        return integrate

    # --- Methods specifically for online learning

    @jax.checkpoint
    def integration_interval(self, state, _):
        outputs = jax.lax.fori_loop(
            0, 1, self.evolve_one_step_stateless, state, unroll=1)
        return outputs, outputs

    def integrate(self, state, length):
        return jax.lax.scan(self.integration_interval, state,
                            length=length)
