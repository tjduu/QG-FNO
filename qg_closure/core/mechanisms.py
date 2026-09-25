"""
Mechanisms to be implemented in a `Model` instance.
"""

import jax
import jax.numpy as jnp
from jax import jit
from jax.tree_util import register_pytree_node_class
jax.config.update("jax_enable_x64", True)
fft_lib = jnp.fft


@register_pytree_node_class
class QGDynamics:
    """Everything but small scale dissipation. Not dealiased.
    """

    solution_mode = 'custom'

    def __init__(self, grid, dt, U_1=0., U_2=0., beta=0., gamma=0.):
        self.grid = grid
        self.dt = dt
        self.U_1 = U_1
        self.U_2 = U_2
        self.beta = beta
        self.gamma = gamma
        self._initialise_base_state_forcing()

    def _initialise_base_state_forcing(self):
        self.beta1 = self.beta + self.grid.F_1 * (self.U_1 - self.U_2)
        self.beta2 = self.beta + self.grid.F_2 * (self.U_2 - self.U_1)
        self.beta_vec = jnp.tile(
            jnp.stack([self.beta1, self.beta2])[:, None, None],
            (1, ) + self.grid.wv.shape)
        self.U_vec = jnp.tile(
            jnp.stack([self.U_1, self.U_2])[:, None, None],
            (1, ) + self.grid.x.shape)

    @jit
    def _rhs(self, qh):
        ph = self.grid._ph_from_qh(qh)
        uh = -self.grid.iky * ph
        vh = self.grid.ikx * ph
        q = fft_lib.irfft2(qh)
        uq = (fft_lib.irfft2(uh) + self.U_vec) * q
        vq = fft_lib.irfft2(vh) * q
        uqh = fft_lib.rfft2(uq)
        vqh = fft_lib.rfft2(vq)
        rhs = -(self.grid.ikx * uqh + self.grid.iky * vqh
                + self.beta_vec * self.grid.ikx * ph)
        bf = self.gamma * self.grid.wv2 * ph
        bf = bf.at[0].set(0.)
        rhs += bf
        return rhs

    def tree_flatten(self):
        children = ()
        aux_data = {'grid': self.grid, 'dt': self.dt,
                    'U_1': self.U_1, 'U_2': self.U_2, 'beta': self.beta,
                    'gamma': self.gamma}
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, **aux_data)


@register_pytree_node_class
class QGDynamicsWithFourierSmoothing(QGDynamics):
    """ Same as QGDynamics but with Fourier smoothing used to dealias the
    nonlinear term.
    """

    def __init__(self, grid, dt, U_1=0., U_2=0., beta=0., gamma=0.):
        super().__init__(grid, dt, U_1=U_1, U_2=U_2, beta=beta, gamma=gamma)
        self.filter = jnp.exp(
            -36. * (2 * grid.kx / grid.dk_x / grid.n_x) ** 36.)
        self.filter *= jnp.exp(
            -36. * (2 * grid.ky / grid.dk_y / grid.n_y) ** 36.)

    @jit
    def _rhs(self, qh):
        ph = self.grid._ph_from_qh(qh)
        uh = -self.grid.iky * ph
        vh = self.grid.ikx * ph
        q = fft_lib.irfft2(qh * self.filter)
        uq = (fft_lib.irfft2(uh * self.filter) + self.U_vec) * q
        vq = fft_lib.irfft2(vh * self.filter) * q
        uqh = fft_lib.rfft2(uq)
        vqh = fft_lib.rfft2(vq)
        rhs = -(self.grid.ikx * uqh + self.grid.iky * vqh
                + self.beta_vec * self.grid.ikx * ph)
        bf = self.gamma * self.grid.wv2 * ph
        bf = bf.at[0].set(0.)
        rhs += bf
        return rhs


@register_pytree_node_class
class SpectralFilter:
    """Exponential spectral filter for applying highly scale-selective but
    non-physical dissipation at small scales.
    """
    solution_mode = 'exact'

    def __init__(self, grid):
        self.grid = grid
        filterfac = 23.6
        cphi = 0.65 * jnp.pi
        wvx = jnp.sqrt(
            (grid.kx * grid.dx) ** 2. + (grid.ky * grid.dx) ** 2.)
        exp_filter = jnp.exp(-filterfac * (wvx - cphi) ** 4.)
        exp_filter = jnp.where(wvx <= cphi, 1., exp_filter)
        self.exp_filter = exp_filter

    @jit
    def __call__(self, qh):
        return qh * self.exp_filter

    def tree_flatten(self):
        children = ()
        aux_data = {'grid': self.grid}
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, **aux_data)


@register_pytree_node_class
class Diffusion:
    """Diffusion with `order` to be specified. Order refers to the power of the
    Laplacian. `order=2.` gives standard Newtonian viscosity; `order>2.` gives
    hyperviscosity; `order=1.` gives linear drag; `order=0.` gives
    large-scale/hyper friction, etc. Note that this acts on the stream
    function.
    """
    solution_mode = "exact"

    def __init__(self, grid, dt, order=2., coefficient=None):
        self.grid = grid
        self.dt = dt
        self.order = order
        self.coefficient = coefficient
        if self.order >= 0.:
            self.multiplier = jnp.exp(
                -self.coefficient * self.dt
                * self.grid.wv2 ** self.order)
        else:
            self.multiplier = jnp.exp(
                -self.coefficient * self.dt
                * self.grid.wv2i ** (-self.order))

    @jit
    def __call__(self, qh):
        ph = self.grid._ph_from_qh(qh)
        ph = ph * self.multiplier
        return self.grid._qh_from_ph(ph)

    def tree_flatten(self):
        children = ()
        aux_data = {'grid': self.grid,
                    'dt': self.dt,
                    'order': self.order,
                    'coefficient': self.coefficient}
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, **aux_data)
