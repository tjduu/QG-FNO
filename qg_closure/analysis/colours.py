import matplotlib.pyplot as plt
import numpy as np

c = plt.get_cmap('Dark2')(np.arange(8) / 8)

param_colours = {
    "ref": 'k',
    "no_closure": 'grey',
    "deterministic": c[2],
    "stochastic": c[1]
}

param_ls = {
    "ref": '-',
    "no_closure": '--',
    "deterministic": '--',
    "stochastic": '-'
}

param_markers = {
    "ref": None,
    "no_closure": 'o',
    "deterministic": 'o',
    "stochastic": 'o'
}
