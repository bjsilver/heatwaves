#%%
import xarray as xr
import os
from constants import MWA_DIR
from mwa import _load_or_cache_aggregated_dep, aggregate_dependent_variable, load_ind_dep_data

CACHE_DIR = os.path.join(MWA_DIR, 'dep_agg_cache')

#%%

_, dep_var = load_ind_dep_data(ind_var_name='cc', dep_var_name='lst')
annual = aggregate_dependent_variable(dep_var, 'annual_mean')