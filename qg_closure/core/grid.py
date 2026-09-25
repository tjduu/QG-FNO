from jax import jit
import jax
from jax.tree_util import register_pytree_node_class
jax.config.update("jax_enable_x64", True)
jnp = jax.numpy


@register_pytree_node_class
class Grid:
    """Object to keep track of physical and spectral spatial domains.
    """

    def __init__(self, n_x, n_y=None, L_x=2 * jnp.pi, L_y=2 * jnp.pi,
                 r_d=15000., H_1=500., H_2=2000.):
        self.n_x = n_x
        if not n_y:
            n_y = n_x
        self.n_y = n_y
        self.L_x = L_x
        self.L_y = L_y
        self.r_d = r_d
        self.H_1 = H_1
        self.H_2 = H_2
        self._construct_grids()
        self._initialise_inversion_matrix()
        self._initialise_matrix()

    def _construct_grids(self):
        """Constructs spatial grids in real and Fourier space. Domain is
        [0, 2pi]^2 with grid points at the centres of a uniform rectangular
        mesh.
        """
        self.x, self.y = jnp.meshgrid(
            self.L_x * jnp.arange(0.5, self.n_x, dtype="float64") / self.n_x,
            self.L_y * jnp.arange(0.5, self.n_y, dtype="float64") / self.n_y)
        self.dx = self.L_x / self.n_x
        self.dy = self.L_y / self.n_y
        self.dk_x = 2 * jnp.pi / self.L_x
        self.dk_y = 2 * jnp.pi / self.L_y
        self.n_kx = self.n_x // 2 + 1
        self.n_ky = self.n_y
        self.kx = self.dk_x * jnp.arange(0., self.n_kx, dtype="float64")
        self.ky = self.dk_y * jnp.append(
            jnp.arange(0., self.n_y / 2, dtype="float64"),
            jnp.arange(-self.n_y / 2, 0., dtype="float64"))
        self.kx, self.ky = jnp.meshgrid(self.kx, self.ky)
        self.ikx = 1j * self.kx
        self.iky = 1j * self.ky
        self.wv2 = self.kx ** 2 + self.ky ** 2
        self.wv = jnp.sqrt(self.wv2)
        self.wv2i = jnp.where(self.wv2 != 0., self.wv2 ** -1, 0)
        self.wv2_nd = (self.kx / self.dk_x) ** 2 + (self.ky / self.dk_y) ** 2

        self.k_d = 1 / self.r_d
        self.delta = self.H_1 / self.H_2
        self.F_1 = self.k_d ** 2 / (1 + self.delta)
        self.F_2 = self.delta * self.F_1

    def _initialise_inversion_matrix(self):
        """Compute the matrix A satisfying ph = A qh.
        """
        A = jnp.zeros((2, 2, self.n_ky, self.n_kx))
        det_inv = (self.wv2 * (self.wv2 + self.F_1 + self.F_2)) ** -1.
        det_inv = det_inv.at[0, 0].set(0.)
        A = A.at[0, 0].set(-self.wv2 - self.F_2)
        A = A.at[0, 1].set(-self.F_1)
        A = A.at[1, 0].set(-self.F_2)
        A = A.at[1, 1].set(-self.wv2 - self.F_1)
        self.A = det_inv * A

    def _initialise_matrix(self):
        """Compute the matrix B satisfying qh = B ph.
        """
        B = jnp.zeros((2, 2, self.n_ky, self.n_kx))
        B = B.at[0, 0].set(-self.wv2 - self.F_1)
        B = B.at[0, 1].set(self.F_1)
        B = B.at[1, 0].set(self.F_2)
        B = B.at[1, 1].set(-self.wv2 - self.F_2)
        self.B = B

    @jit
    def _ph_from_qh(self, qh):
        """Compute ph from qh.
        """
        return jnp.einsum('ijkl,jkl->ikl', self.A, qh)

    @jit
    def _qh_from_ph(self, ph):
        """Compute qh from ph.
        """
        return jnp.einsum('ijkl,jkl->ikl', self.B, ph)

    def tree_flatten(self):
        children = ()
        aux_data = {"n_x": self.n_x,
                    "n_y": self.n_y,
                    "L_x": self.L_x,
                    "L_y": self.L_y,
                    'r_d': self.r_d,
                    'H_1': self.H_1,
                    'H_2': self.H_2}
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, **aux_data)
