"""Script for computing climate assessment measures.
"""

import jax
import numpy as np
import pickle
import qg_closure.analysis.diagnostics as diagnostics
from qg_closure.config import DATA_DIR, MODEL_DIR
from qg_closure.pipeline_config import WINDOW_LENGTHS, COARSE_FACTOR, LONG_RUN_SAMPLE_INTERVAL, LONG_RUN_YEARS
from qg_closure.core.model import Model
from qg_closure.utils import coarsen_model
jnp = jax.numpy

# Check if output already exists
output_file = DATA_DIR / "specs_val.pkl"
if output_file.exists():
    print(f"Spectrum errors already computed ({output_file}), skipping.")
    exit(0)

m_coarse = coarsen_model(Model.load(
    DATA_DIR / "nx1024" / "m.pkl"), factor=COARSE_FACTOR)
ssd_filter = m_coarse.mechanisms['spectral_filter'].exp_filter


# Prepare reference data from high resolution model.
ref_data = np.load(
    DATA_DIR / "nx1024" / "validation_data.npy")[:: LONG_RUN_SAMPLE_INTERVAL]
ref_data *= ssd_filter

# Bookkeeping: getting data from all parameterisations.

models = [
    "no_closure",
    "deterministic",
    "stochastic"
]


def get_data(model_name):
    ls = []
    ds = []
    for length in WINDOW_LENGTHS:
        try:
            ds_ = np.load(
                MODEL_DIR / model_name / f"long_run_{LONG_RUN_YEARS}yr_l{length}" / "qh.npy")
            ds.append(ds_)

            # Data might contain NaNs
            ls.append(length)
        except:
            print(
                f"No 100yr data for {model_name} and length {length}.")

    return ls, ds


lss = []
dss = []
for model_name in models:
    ls, ds = get_data(model_name)
    lss.append(ls)
    dss.append(ds)

data = tuple(zip(models, lss, dss))


# Isotropic eddy kinetic energy spectrum

def spectrum(qh):
    return diagnostics.height_averaged_isotropic_EKE_spectrum(m_coarse, qh)


v_spectrum = jax.vmap(spectrum)


def compute_time_averaged_eke_spec(qh):
    kr, specs = v_spectrum(qh)
    return kr[..., 0, :], jnp.mean(jnp.stack(specs), axis=0)


avg_specs = []
for i in range(len(models)):
    avg_specs_i = []
    for j in range(len(data[i][1])):
        kr, avg_spec = compute_time_averaged_eke_spec(data[i][2][j])
        avg_specs_i.append(avg_spec)
    avg_specs.append(avg_specs_i)


kr_ref, avg_spec_ref = compute_time_averaged_eke_spec(ref_data)


cutoff = 2/3
cutoff_kr = jnp.sum(kr_ref < m_coarse.grid.kx.max() * cutoff)


def Delta_E(kr, spec, spec_ref, cutoff_kr):
    return np.mean((jnp.log(spec[:cutoff_kr])
                   - jnp.log(spec_ref[:cutoff_kr])) ** 2)


eke_errors = []
for i in range(len(models)):
    eke_errors_i = []
    for j in range(len(data[i][1])):
        eke_errors_i.append(
            Delta_E(kr, avg_specs[i][j], avg_spec_ref, cutoff_kr))
    eke_errors.append(eke_errors_i)


results = {'params_specs': tuple(zip(models, lss, avg_specs, eke_errors)),
           'kr': kr_ref, 'spec_ref': avg_spec_ref}


with open(DATA_DIR / "specs_val.pkl", "wb") as file:
    pickle.dump(results, file)
