"""
Figure 5: Kinetic energy spectrum error as a function of training window
length.

Compares spectrum error (ΔE) for models trained with different window
lengths:
- No closure baseline (constant error)
- Deterministic closures (error minimized at w=12 days, then increases
  for longer windows)
- Stochastic closures (improved across all window lengths)

The spectrum error metric measures deviations in the kinetic energy
cascade across wavenumbers.

Figure 6: Height-averaged isotropic kinetic energy spectra for best-performing
window lengths.

Outputs:
    figure_5.pdf
    figure_6.pdf
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import pickle
import numpy as np
from qg_closure.config import DATA_DIR, FIGURE_DIR
from qg_closure.core.model import Model
from qg_closure.utils import coarsen_model
from qg_closure.analysis.colours import param_colours, param_markers, param_ls
plt.ioff()

suffix = "_val"

with open(DATA_DIR / f"specs{suffix}.pkl", "rb") as file:
    results = pickle.load(file)

params = results['params_specs']
kr = results['kr']
spec_ref = results['spec_ref']

models = ["no_closure",
          "deterministic",
          "stochastic"]

model_labels = ["no_closure",
                "deterministic",
                "stochastic"]

legend_names = ["No closure",
                "Deterministic",
                "Stochastic"]


# Isotropic EKE spectrum errors against w

day_n = 12

plt.figure(figsize=(5, 4))
for model_ind, model_name in enumerate(models):
    if model_ind in [0, 1, 2]:  # all three models
        if model_ind == 0:
            # No closure: plot horizontal line at mean error
            w = np.linspace(0, 100, 10)
            error_val = np.mean(params[model_ind][-1])
            plt.plot(w, np.ones_like(w) * error_val,
                     ls=param_ls[model_labels[model_ind]],
                     c=param_colours[model_labels[model_ind]],
                     label=legend_names[model_ind])
        else:
            plt.plot(np.array(params[model_ind][1]) / day_n, params[model_ind][-1],
                     ls=param_ls[model_labels[model_ind]],
                     c=param_colours[model_labels[model_ind]],
                     marker=param_markers[model_labels[model_ind]],
                     label=legend_names[model_ind])
plt.yscale('log')
plt.xlim(0, 100)
plt.xlabel(r'Window length (days)')
plt.ylabel(r'Kinetic energy spectrum error')
plt.legend(loc='upper right')
plt.grid()
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / ("figure_5.pdf"),
    dpi=576)
plt.close()


# Isotropic EKE spectra with best w
best_lengths = [np.nanargmin(
    np.array(params[i][-1]), axis=0) for i in range(len(models))]
best_errors = [np.nanmin(
    np.array(params[i][-1]), axis=0) for i in range(len(models))]

plt.figure(figsize=(5, 3.3))
plt.loglog(kr, spec_ref, label='Reference', c=param_colours['ref'])
for i in range(len(models)):
    if i in [0, 1, 2]:  # all three models
        plt.loglog(kr, params[i][2][best_lengths[i]],
                   # + f" (error: {best_errors[i]:.2e})",
                   label=legend_names[i],
                   c=param_colours[model_labels[i]],
                   ls=param_ls[model_labels[i]])
plt.legend(loc='lower center')
plt.grid()
plt.xlim(kr.min(), kr.max())
plt.ylim(1e-2, 5e2)
plt.xlabel(r"$\kappa$, $\mathrm{m}^{-1}$")

plt.ylabel(r"Kinetic energy spectrum ($\mathrm{m}^3\mathrm{s}^{-2}$)")
plt.tight_layout()
plt.savefig(
    FIGURE_DIR / ("figure_6.pdf"),
    dpi=576)
plt.close()
