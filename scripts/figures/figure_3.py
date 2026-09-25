"""
Figure 3: Mean energy score vs. lead time for stochastic closures with
various window lengths.

Demonstrates how online learning with longer training windows improves
forecasting skill across multiple lead times. Compares window lengths from
2 hours to 60 days.

Outputs:
    figure_3.pdf
"""

from qg_closure.config import DATA_DIR, FIGURE_DIR
from qg_closure.core.model import Model
from qg_closure.utils import coarsen_model
from qg_closure.analysis.scores_np import energy, l2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from qg_closure.analysis.colours import param_colours, param_markers, param_ls

lengths = np.array([1, 1 * 12, 8 * 12, 12 * 12, 28 * 12, 60 * 12])
lengths_str = ['2 hours', '1 day', '8 days',
               '12 days', '28 days', '60 days']
df = pd.read_pickle(
    DATA_DIR / 'scores_pnas.pkl')


model_labels = df["label"]

# Plot MP and DMP converging with length

cm = 'gray_r'

plt.figure(figsize=(5, 4))
plt.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
t = np.arange(31)
plt.plot(t, df["scores"][0][0].mean(axis=0),
         ls=param_ls[model_labels[0]],
         c=param_colours[model_labels[0]],
         label="No closure",
         markeredgewidth=0)

# Plot stochastic model with different window lengths
for j in [2, ]:  # j=2 is stochastic model
    for i in range(len(lengths)):
        if df["scores"][j][i] is not None:
            plt.plot(t, df["scores"][j][i].mean(axis=0),
                     ls=param_ls[model_labels[j]],
                     marker=param_markers[model_labels[j]],
                     c=plt.get_cmap(cm)((i + 1) / len(lengths)),
                     label=r"$w=$" + lengths_str[i],
                     alpha=0.8, markeredgewidth=0)
plt.xlim(0., t.max())
plt.ylim(0., 2e-4)
plt.xlabel('Lead time (days)')
plt.ylabel('Mean energy score')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "figure_3.pdf")
plt.close('all')
