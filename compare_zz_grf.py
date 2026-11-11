#%%

import xarray as xr
from constants import TMAX_RECHUNKED_FILE, GRF_RESULTS_DIR, ELEV_PATH, LST_DIR, STORAGE_DIR, HANSEN_DIR
from ufuncs import ensure_match_coords
from dask.diagnostics import ProgressBar
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from ufuncs import get_amazon_basin_mask
from ufuncs_plot import _add_gridlines
import contextily as ctx
from ufuncs import local_cluster
import numpy as np
import pandas as pd
from constants import ZZ_ORIGINAL_RES

zz = xr.open_zarr(TMAX_RECHUNKED_FILE)['Ta_TMAX'] / 10
grf = xr.open_zarr(GRF_RESULTS_DIR+'predictions/gam_noelev/grf_tmax_2003_2020.zarr')['tmax'] 
elev = xr.open_dataset(ELEV_PATH)['elevation']
lst = xr.open_zarr(LST_DIR+'regridded_rechunked.zarr')['LST'] / 10

cc = xr.open_zarr(HANSEN_DIR+'hansen_tc_2000_2024_rechunked.zarr', 
                        consolidated=False)['tree_cover']

AMAZON_BASIN = get_amazon_basin_mask(buffer_km=0)['vector']
basin_mask = get_amazon_basin_mask(buffer_km=0)['raster']

# ensure coords between the two datasets are aligned
grf, zz = ensure_match_coords(grf, zz)
elev, zz = ensure_match_coords(elev, zz)
lst, zz = ensure_match_coords(lst, zz)
cc, zz = ensure_match_coords(cc, zz)
ds = xr.Dataset({'zz': zz, 'grf': grf, 'elev': elev, 'lst': lst})
ds['diff'] = ds['grf'] - ds['zz']

def plot_comparison(ds_mean, 
                    add_gridlines=False, gridline_interval=5,
                    wspace=0.05, hspace=0.05):
    xmin, xmax = ds_mean.lon.min().values, ds_mean.lon.max().values
    ymin, ymax = ds_mean.lat.min().values, ds_mean.lat.max().values





    fig, axes = plt.subplots(2, 3, figsize=(15, 10), subplot_kw={'projection': ccrs.PlateCarree()})

    tmax_vmin = min(ds_mean['zz'].quantile(.05), ds_mean['grf'].quantile(.05))
    tmax_vmax = max(ds_mean['zz'].quantile(.95), ds_mean['grf'].quantile(.95))

    # zz ax 
    ds_mean['zz'].plot.imshow(ax=axes[0, 0], cmap='magma', add_colorbar=True, vmin=tmax_vmin, vmax=tmax_vmax,
                              cbar_kwargs={'label': 'Tmax (°C)', 'orientation': 'vertical',
                                           'shrink': 0.5, 'pad': 0.02})
    axes[0, 0].set_title('ZZ mean Tmax 2003-2020')

    # grf ax
    ds_mean['grf'].plot.imshow(ax=axes[0, 1], cmap='magma', add_colorbar=True, vmin=tmax_vmin, vmax=tmax_vmax,
                               cbar_kwargs={'label': 'Tmax (°C)', 'orientation': 'vertical',
                                            'shrink': 0.5, 'pad': 0.02})
    axes[0, 1].set_title('GRF mean Tmax 2003-2020')

    # elev
    ds_mean['elev'].plot.imshow(ax=axes[1, 0], cmap='terrain', add_colorbar=True, 
                                vmin=ds_mean['elev'].quantile(.01), vmax=ds_mean['elev'].quantile(.99),
                                cbar_kwargs={'label': 'Elevation (m)', 'orientation': 'vertical',
                                                'shrink': 0.5, 'pad': 0.02})
    axes[1, 0].set_title('Elevation')

    # satellite
    axes[1, 1].set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())
    ctx.add_basemap(axes[1, 1], crs="EPSG:4326", source=ctx.providers.Esri.WorldImagery,
                    attribution='')
    axes[1, 1].set_title('Satellite Imagery')
    # invisible colorbar so this axes loses the same space as the others
    dummy = fig.colorbar(plt.cm.ScalarMappable(), ax=axes[1, 1], orientation='vertical',
                        shrink=0.5, pad=0.02)
    dummy.ax.set_visible(False)


    # diff ax
    diff_llim, diff_ulim = ds_mean['diff'].quantile(.01), ds_mean['diff'].quantile(.99)
    diff_lim = max(abs(diff_llim), abs(diff_ulim))
    diff_vmin, diff_vmax = -diff_lim, diff_lim
    ds_mean['diff'].plot.imshow(ax=axes[1, 2], cmap='RdBu_r', add_colorbar=True, 
                                vmin=diff_vmin, vmax=diff_vmax,
                                cbar_kwargs={'label': 'Difference (°C)', 'orientation': 'vertical',
                                             'shrink': 0.5, 'pad': 0.02})
    axes[1, 2].set_title('GRF - ZZ')

    # LST ax
    lst_vmin, lst_vmax = ds_mean['lst'].quantile(.05), ds_mean['lst'].quantile(.95)
    ds_mean['lst'].plot.imshow(ax=axes[0, 2], cmap='plasma', add_colorbar=True, vmin=lst_vmin, vmax=lst_vmax,
                              cbar_kwargs={'label': 'LST (°C)', 'orientation': 'vertical',
                                           'shrink': 0.5, 'pad': 0.02})
    axes[0, 2].set_title('LST mean 2003-2020')

    for ax in axes.flatten():
        # plot the basin
        ax.set_extent([xmin, xmax, ymin, ymax], crs=ccrs.PlateCarree())
        if add_gridlines:
            _add_gridlines(ax, tick_interval=gridline_interval)
        AMAZON_BASIN.boundary.plot(ax=ax, color='grey', linewidth=1)
        ax.set_xlabel('')
        ax.set_ylabel('')
    # make the axes closer together
    fig.subplots_adjust(wspace=wspace, hspace=hspace)


#%%
with local_cluster(n_workers=6, threads_per_worker=6, memory_limit='110GB',
                   processes=True, dashboard_address=':2579',
                   suppress_dask_warnings=False) as cluster:
    ds_mean = ds.mean('time').compute()

#%% slice ds mean to max valid value of ds['grf']
grf_small = ds_mean['grf'].dropna(dim='lat', how='all').dropna(dim='lon', how='all')
ds_mean = ds_mean.sel(lat=slice(grf_small.lat.min(), grf_small.lat.max()), 
                      lon=slice(grf_small.lon.min(), grf_small.lon.max()))


#%% compare for some smaller areas

#%%
plot_comparison(ds_mean.sel(lat=slice(-9, -8), lon=slice(-56, -55)), 
                     add_gridlines=True, gridline_interval=1,
                    wspace=0.1, hspace=0.15)

#%%
plot_comparison(ds_mean, hspace=-.2)

#%% look at some specific areas

plot_comparison(ds_mean.sel(lat=slice(-13, -11), lon=slice(-62, -60)), 
                    add_gridlines=False, gridline_interval=.5,
                wspace=0.2, hspace=-.2)

#%%
plot_comparison(ds_mean.sel(lat=slice(-14, -12), lon=slice(-62, -60)), 
                add_gridlines=True, gridline_interval=.5,
                wspace=0.2, hspace=-0.2)

#%%

plot_comparison(ds_mean.sel(lat=slice(-9, -8), lon=slice(-56, -55)), 
                add_gridlines=True, gridline_interval=1,
                wspace=0.1, hspace=0.15)

#%%


ds, basin_mask = ensure_match_coords(ds, basin_mask)
ds, cc = ensure_match_coords(ds, cc)

am = ds[['zz', 'grf', 'lst']].where(basin_mask==0)
am  = am.resample(time='YS').mean()
with local_cluster(n_workers=6, processes=True, dashboard_address=':2578',
                   threads_per_worker=12, memory_limit='100GB',
                   suppress_dask_warnings=False) as cluster:
    start_forested = cc[0] > 80
    end_forested = cc[-1] > 80

    defor = am.where(start_forested & end_forested).compute()

#%%

fig, ax = plt.subplots(figsize=[9,5])
ax2 = ax.twinx()

# plot the zz and grf mean tmax over the deforested areas
defor['zz'].mean(['lat', 'lon']).plot(ax=ax, color='blue', label='ZZ mean Tmax')
# defor['grf'].mean(['lat', 'lon']).plot(ax=ax, color='orange', label='GRF mean Tmax')
# ax.set_ylabel('Mean Tmax (°C)')

# plot the LST mean over the deforested areas
defor['lst'].mean(['lat', 'lon']).plot(ax=ax2, color='green', label='LST mean')
ax2.set_ylabel('Mean LST (°C)')

#%%
date = '2015-01-01'

zz0 = ds['zz'].loc[{'time': date}].squeeze()
grf0 = ds['grf'].loc[{'time': date}].squeeze()
diff = grf0 - zz0
diff.dropna(dim='lat', how='all').dropna(dim='lon', how='all').plot.imshow(cmap='RdBu_r', vmin=-5, vmax=5)

#%%
with local_cluster(n_workers=4, processes=True, dashboard_address=':2578',
                   threads_per_worker=48, memory_limit='100GB',
                   suppress_dask_warnings=False) as cluster:
    adiff = ds['diff'].resample({'time':'YS'}).mean().compute()
    adiff = adiff.dropna(dim='lat', how='all').dropna(dim='lon', how='all')

#%%
adiff[1].loc[{'lat':slice(-15, -10), 
               'lon':slice(-65, -55)}].plot.imshow(vmin=-2, vmax=2, cmap='RdBu_r')

#%%
with local_cluster(n_workers=4, processes=True, dashboard_address=':2578',
                   threads_per_worker=48, memory_limit='100GB',
                   suppress_dask_warnings=False) as cluster:
    grf_amean = ds['grf'].resample({'time':'YS'}).mean().compute()
    grf_amean = grf_amean.dropna(dim='lat', how='all').dropna(dim='lon', how='all')

#%%
elev = ds['elev'].loc[{'lat':slice(adiff.lat.min(), adiff.lat.max()), 
                      'lon':slice(adiff.lon.min(), adiff.lon.max())}]
binned = grf_amean.groupby_bins(elev, bins=np.arange(0, 4000, 100)).mean()
binned.plot()

#%%
cc = xr.open_zarr(HANSEN_DIR+'hansen_tc_2000_2024_rechunked.zarr', 
                        consolidated=False)['tree_cover']
amean_grf, cc = ensure_match_coords(grf_amean, cc)
cc = cc.loc[{'lat':slice(grf_amean.lat.min(), grf_amean.lat.max()), 
             'lon':slice(grf_amean.lon.min(), grf_amean.lon.max())}].loc[{'lat':slice(-15, -10), 
               'lon':slice(-65, -55)}]

cmap = plt.get_cmap('viridis')
norm = plt.Normalize(vmin=2003, vmax=2020)
slopes = pd.Series(index=np.arange(2003, 2021), dtype=float)
for year in range(2003, 2021):
    binned = grf_amean.loc[{'lat':slice(-15, -10), 
    
                'lon':slice(-65, -55)}].loc[{'time':f'{year}-01-01'}].squeeze().groupby_bins(cc.loc[{'time':year}], bins=np.arange(0, 100, 5)).mean()
    binned.plot(color=cmap(norm(year)), label=str(year))

plt.legend(title='Year', bbox_to_anchor=(1.05, 1), loc='lower left', ncol=3)
#%%

grf_amean[15].loc[{'lat':slice(-15, -10), 
               'lon':slice(-70, -65)}].plot.imshow(vmin=20, vmax=35, cmap='magma')

#%%
tlat, tlon = (np.float64(-13.133498063448824), np.float64(-60.23304105578147))
ds_bit = ds.loc[{'lat':slice(tlat-ZZ_ORIGINAL_RES*4, tlat+ZZ_ORIGINAL_RES*3),
                 'lon':slice(tlon-ZZ_ORIGINAL_RES*4, tlon+ZZ_ORIGINAL_RES*3)}]

ds_mean = ds_bit.resample({'time':'YS'}).mean().compute()

#%%
plot_comparison(ds_mean.loc[{'time':slice('2003-01-01', '2007-01-01')}].mean('time').squeeze(), add_gridlines=True, gridline_interval=0.5, wspace=0.1, hspace=0.1)
plot_comparison(ds_mean.loc[{'time':slice('2009-01-01', '2013-01-01')}].mean('time').squeeze(), add_gridlines=True, gridline_interval=0.5, wspace=0.1, hspace=0.1)


#%%
if __name__ == '__main__':
    with local_cluster(n_workers=4, processes=True, dashboard_address=':2578',
                    threads_per_worker=48, memory_limit='100GB',
                    suppress_dask_warnings=False) as cluster:

        pre = ds.loc[{'time':slice('2003-01-01', '2007-01-01')}].mean('time').compute().dropna(dim='lat', how='all').dropna(dim='lon', how='all')
        post = ds.loc[{'time':slice('2009-01-01', '2013-01-01')}].mean('time').compute().dropna(dim='lat', how='all').dropna(dim='lon', how='all')


#%%%
pre['diff'].dropna(dim='lat', how='all').dropna(dim='lon', how='all').plot.imshow(vmin=-2, vmax=2, cmap='RdBu_r')
post['diff'].dropna(dim='lat', how='all').dropna(dim='lon', how='all').plot.imshow(vmin=-2, vmax=2, cmap='RdBu_r')

diff = post['diff'] - pre['diff']
diff.dropna(dim='lat', how='all').dropna(dim='lon', how='all').plot.imshow(vmin=-2, vmax=2, cmap='RdBu_r')

#%%

    
pds = ds.loc[{'lat':slice(-10.8, -10.2), 'lon':slice(-72.8, -72.2)}].mean('time').compute().squeeze()

plot_comparison(pds, add_gridlines=True, gridline_interval=1, wspace=0.2, hspace=0)

#%%
grf_old = xr.open_zarr(GRF_RESULTS_DIR+'predictions/grf_tmax_2003_2020.zarr')['tmax'] 
grf_new = xr.open_zarr(GRF_RESULTS_DIR+'predictions/gam_noelev/grf_tmax_2003_2020.zarr')['tmax'] 

grf_old, grf_new = ensure_match_coords(grf_old, grf_new)

ds = xr.Dataset({'grf_old': grf_old, 'grf_new': grf_new, 'elev': elev, 'lst': lst})

fig = plt.figure(figsize=(12, 12))
axes = fig.subplots(2, 2, subplot_kw={'projection': ccrs.PlateCarree()})
ds.loc[{'lat':slice(-14, -12), 'lon':slice(-62, -60)}].mean('time').compute().squeeze()['grf_old'].plot.imshow(ax=axes[0], cmap='magma', add_colorbar=True, vmin=28, vmax=33,
                              cbar_kwargs={'label': 'Tmax (°C)', 'orientation': 'vertical',
                                           'shrink': 0.5, 'pad': 0.02})
axes[0].set_title('Old method mean Tmax 2003-2020')
ds.loc[{'lat':slice(-14, -12), 'lon':slice(-62, -60)}].mean('time').compute().squeeze()['grf_new'].plot.imshow(ax=axes[1], cmap='magma', add_colorbar=True, vmin=28, vmax=33,
                              cbar_kwargs={'label': 'Tmax (°C)', 'orientation': 'vertical',
                                           'shrink': 0.5, 'pad': 0.02})
axes[1].set_title('New method mean Tmax 2003-2020')
fig.subplots_adjust(wspace=0)