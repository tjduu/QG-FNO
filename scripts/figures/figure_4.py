"""
Figure 4: Energy score comparison between deterministic, stochastic, and
no-closure models.

Compares mean energy scores across lead times (1-30 days) for:
- No closure baseline
- Deterministic online-trained closure (w=12 days)
- Stochastic online-trained closure (w=60 days)

Demonstrates superior forecasting performance of stochastic closures.

Outputs:
    figure_4.pdf
"""

from qg_closure.config import DATA_DIR, FIGURE_DIR
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from qg_closure.analysis.colours import param_colours, param_markers, param_ls

plt.ioff()

# Use PNAS dataset (includes extra window length for better coverage)
lengths = np.array([1, 1 * 12, 8 * 12, 12 * 12, 28 * 12, 60 * 12])
lengths_str = ['2 hours', '1 day', '8 days', '12 days', '28 days', '60 days']
df = pd.read_pickle(DATA_DIR / 'scores_pnas.pkl')

model_labels = df["label"]

# Plot comparison of all models trained with optimal window lengths
model_labels_edited = model_labels.copy()
model_labels_edited[0] = "No closure"
model_labels_edited[1] = "Deterministic"
model_labels_edited[2] = "Stochastic"

fig = plt.figure(figsize=(5, 4))
plt.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
t = np.arange(31)

# No closure baseline (window length = 1, i.e., offline)
plt.plot(t, df["scores"][0][0].mean(axis=0),
         ls=param_ls[model_labels[0]],
         c=param_colours[model_labels[0]],
         marker=param_markers[model_labels[0]],
         label=model_labels_edited[0],
         markeredgewidth=0)

# Deterministic and stochastic closures at their optimal window lengths
for j in range(len(df["scores"])):
    if np.isin(j, [1, 2]):  # only deterministic (j=1) and stochastic (j=2)
        if j == 1:
            # Deterministic: optimal window is 12 days (index 3)
            i = 3
        else:
            # Stochastic: optimal window is 60 days (last index)
            i = len(lengths) - 1
        if df["scores"][j][i] is not None:
            plt.plot(t, df["scores"][j][i].mean(axis=0),
                     ls=param_ls[model_labels[j]],
                     c=param_colours[model_labels[j]],
                     marker=param_markers[model_labels[j]],
                     label=model_labels_edited[j],
                     markeredgewidth=0)

plt.xlim(0., t.max())
plt.ylim(0., 2.25e-4)
plt.xlabel('Lead time (days)')
plt.ylabel('Mean energy score')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIGURE_DIR / "figure_4.pdf", dpi=576)
plt.close('all')
