#%%
import xarray as xr
import os
from constants import STORAGE_DIR
from mwa import  load_ind_dep_data
from ufuncs import local_cluster


#%%
def write_annual_mean_lst():
    _, lst = load_ind_dep_data(ind_var_name='cc', dep_var_name='lst')
    annual = lst.resample(time='YS').mean(dim='time')
    annual.coords['time'] = annual['time.year']
    annual = annual.rename({'time':'year'})
    sdir = STORAGE_DIR+'lst/day/annual_mean'
    annual.to_zarr(sdir+'/annual_mean_lst.zarr', mode='w')

#%%
if __name__ == '__main__':
    with local_cluster(n_workers=1, threads_per_worker=128, memory_limit='600GB') as cluster:
        write_annual_mean_lst()