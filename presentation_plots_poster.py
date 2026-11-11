#%%

import dask
from dask.diagnostics import ProgressBar
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import contextily as ctx
from mwa import load_ind_dep_data, _coarsen_mean_min_valid
from constants import FIGDIR, TMAX_RECHUNKED_FILE, ELEV_PATH, STORAGE_DIR, LST_DIR, GRF_RESULTS_DIR
from calculate_heatdays_heatwaves import remove_short_runs
import imageio.v3 as iio
from tqdm import tqdm
import numpy as np
import cartopy.feature as cf
import os
from ufuncs import get_amazon_basin_mask 
from mwa import _load_canopy_cover_and_loss
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap
from calc_era5_percentiles import load_era5_t2m
import pandas as pd
from obs_data import get_harmonised_data
import regionmask


ASLICE = dict(lat=slice(-11.5, -9.5), lon=slice(-64.5, -62.5))
AMAZON_BASIN = get_amazon_basin_mask(buffer_km=0)['vector'].to_crs(ccrs.PlateCarree())

FIGPATH = FIGDIR + 'presentation_plots_poster/'


def basin_figure(width=12, height=12):
    fig, ax = plt.subplots(figsize=(width, height), subplot_kw={'projection': ccrs.PlateCarree()})
    # set extent to basin + 1 degree
    ax.set_extent([AMAZON_BASIN.total_bounds[0]-1, AMAZON_BASIN.total_bounds[2]+1,
                AMAZON_BASIN.total_bounds[1]-1, AMAZON_BASIN.total_bounds[3]+1], crs=ccrs.PlateCarree())


    ax.patch.set_alpha(0)
    # ensure no whitespace at edges
    plt.tight_layout()
    # ensure no black axis outline
    ax.spines['geo'].set_visible(False)
    return fig, ax

def cache_data(da, cache_name, recache=False):
    CACHE_DIR = STORAGE_DIR + 'cache/'
    if not os.path.exists(CACHE_DIR):
        os.makedirs(CACHE_DIR)
    cache_path = CACHE_DIR + f'{cache_name}.zarr'
    if not recache and os.path.exists(cache_path):
        return xr.open_zarr(cache_path)
    else:
        with dask.config.set(num_threads=64):
            with ProgressBar():
                ds = da.to_dataset(name=da.name)
                # drop encoding inherited from the source store (e.g. zarr v2 numcodecs Blosc),
                # which zarr 3 rejects when writing
                for v in ds.variables.values():
                    v.encoding = {}
                ds.to_zarr(cache_path, mode='w')
        return da

def aslice_figure():
    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw={'projection': ccrs.PlateCarree()})
    # set extent to aslice
    ax.set_extent([ASLICE['lon'].start, ASLICE['lon'].stop,
                ASLICE['lat'].start, ASLICE['lat'].stop], crs=ccrs.PlateCarree())
    # make axis background transparent
    ax.patch.set_alpha(0)
    # ensure no whitespace at edges
    plt.tight_layout()
    # ensure no black axis outline
    ax.spines['geo'].set_visible(False)
    return fig, ax

def save_pixels_clean(fig, ax, da, path, **kwargs):
    """Crop the axes exactly to the outer edges of the pixels in da and save without margins.

    Using the nominal ASLICE bounds leaves a strip with no data where the first/last pixel
    edge falls inside them, which shows as a white line.
    """
    lons, lats = da['lon'].values, da['lat'].values
    dx, dy = abs(lons[1] - lons[0]), abs(lats[1] - lats[0])
    ax.set_extent([lons.min() - dx/2, lons.max() + dx/2,
                   lats.min() - dy/2, lats.max() + dy/2], crs=ccrs.PlateCarree())
    ax.set_title('')
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0, **kwargs)

#%% load data
lst = xr.open_zarr(LST_DIR+'regridded_rechunked.zarr')['LST'] / 10
lst_mean = lst.mean(dim='time')
lst_mean = cache_data(lst_mean, 'lst_mean')


cc, cc_loss = _load_canopy_cover_and_loss()

zz_tmax = xr.open_zarr(TMAX_RECHUNKED_FILE)['Ta_TMAX']
zz_tmax_mean = zz_tmax.mean(dim='time')
zz_tmax_mean = cache_data(zz_tmax_mean, 'zz_tmax_mean') / 10
grf_tmax = xr.open_zarr(GRF_RESULTS_DIR+ 'predictions/gam_noelev/grf_tmax_2003_2020.zarr')['tmax']
grf_tmax_mean = grf_tmax.mean(dim='time')
grf_tmax_mean = cache_data(grf_tmax_mean, 'grf_tmax_mean')

era = load_era5_t2m()
era_mean = era.mean(dim='time')
era_mean = cache_data(era_mean, 'era_mean') 
# land mask ERA5 with regionmask
era_land_mask = regionmask.defined_regions.natural_earth_v5_1_2.land_110.mask(era_mean)
era_mean = era_mean.where(era_land_mask.notnull())

elev = xr.open_dataset(ELEV_PATH)['elevation']
all_obs, meta, _ = get_harmonised_data()


#%% satellite imagery with deforestation
colors = [(1, 0, 0, 0), (1, 0, 0, 1)]
cm = LinearSegmentedColormap.from_list('transparent_red', colors, N=256)

fig, ax = basin_figure()
ctx.add_basemap(ax, crs=ccrs.PlateCarree(), source=ctx.providers.Esri.WorldImagery,
                zoom_adjust=2)
cc_loss[-1].plot.imshow(ax=ax, cmap=cm, add_colorbar=False)
ax.set_title('')
# add box for inset zoom area
ax.add_patch(plt.Rectangle((ASLICE['lon'].start, ASLICE['lat'].start),
                           ASLICE['lon'].stop - ASLICE['lon'].start,
                           ASLICE['lat'].stop - ASLICE['lat'].start,
                           fill=False, edgecolor='white', linewidth=2, zorder=10))
ax.set_extent([AMAZON_BASIN.total_bounds[0]+2, AMAZON_BASIN.total_bounds[2]-2,
                AMAZON_BASIN.total_bounds[1]+2, AMAZON_BASIN.total_bounds[3]-2], crs=ccrs.PlateCarree())
fig.savefig(FIGPATH + 'amazon_basin_satellite_deforestation.png', dpi=400, bbox_inches='tight', transparent=True)

#%% lst image
fig, ax = basin_figure()
vmin = lst_mean['LST'].quantile(0.01).compute().item()
vmax = lst_mean['LST'].quantile(0.95).compute().item()
ctx.add_basemap(ax, crs=ccrs.PlateCarree(), source=ctx.providers.Esri.WorldImagery,
                zoom_adjust=2)
lst_mean['LST'].plot(ax=ax, cmap='plasma', add_colorbar=False, 
                     transform=ccrs.PlateCarree(), 
                     alpha=lst_mean['LST'].notnull(),
                     vmin=vmin, vmax=vmax)
ax.set_title('')
# add box for inset zoom area
ax.add_patch(plt.Rectangle((ASLICE['lon'].start, ASLICE['lat'].start),
                           ASLICE['lon'].stop - ASLICE['lon'].start,
                           ASLICE['lat'].stop - ASLICE['lat'].start,
                           fill=False, edgecolor='white', linewidth=2, zorder=10))
ax.set_extent([AMAZON_BASIN.total_bounds[0]+2, AMAZON_BASIN.total_bounds[2]-2,
                AMAZON_BASIN.total_bounds[1]+2, AMAZON_BASIN.total_bounds[3]-2], crs=ccrs.PlateCarree())
fig.savefig(FIGPATH + 'amazon_basin_lst.png', dpi=400, bbox_inches='tight', transparent=True)

#%% satellite inset zoom
inset_zoom_area =  dict(lat=slice(-11.5, -9.5), lon=slice(-64.5, -62.5))
fig, ax = aslice_figure()

ctx.add_basemap(ax, crs=ccrs.PlateCarree(), source=ctx.providers.Esri.WorldImagery,
                zoom_adjust=2, attribution=False)

fig.savefig(FIGPATH + 'inset_zoom_area.png', dpi=400, bbox_inches='tight', transparent=True)

#%% lst inset zoom
fig, ax = aslice_figure()
vmin = lst_mean['LST'].loc[ASLICE].quantile(0.01).compute().item()
vmax = lst_mean['LST'].loc[ASLICE].quantile(0.95).compute().item()
lst_mean['LST'].loc[ASLICE].plot(ax=ax, cmap='plasma', add_colorbar=False, 
                     transform=ccrs.PlateCarree(), 
                     vmin=vmin, vmax=vmax)
ax.set_title('')
fig.savefig(FIGPATH + 'inset_zoom_area_lst.png', dpi=400, bbox_inches='tight', transparent=True)

#%% basin zz with stations

pdf = all_obs.mean()
pdf.name = 'obs_mean'
pdf = pd.merge(pdf, meta.set_index('station_id'), left_index=True, right_index=True)

fig, ax = basin_figure(width=8, height=8)
zz_vmin = zz_tmax_mean['Ta_TMAX'].quantile(0.1).compute().item()
zz_vmax = zz_tmax_mean['Ta_TMAX'].quantile(0.95).compute().item()
zz_tmax_mean['Ta_TMAX'].plot(ax=ax, cmap='magma', 
                  transform=ccrs.PlateCarree(),
                  vmin=25, vmax=34, add_colorbar=False)

# plot basin outline
AMAZON_BASIN.boundary.plot(ax=ax, edgecolor='grey', linewidth=1, zorder=10)

# plot stations
ax.scatter(pdf['lon'], pdf['lat'], c=pdf['obs_mean'],
                 cmap='magma', vmin=zz_vmin, vmax=zz_vmax, s=66, 
                 edgecolor='black', linewidth=0.5, zorder=11)

fig.savefig(FIGPATH + 'amazon_basin_zz_tmax_with_stations.png', dpi=400, bbox_inches='tight', transparent=True)

#%%
pdf = all_obs.mean()
pdf.name = 'obs_mean'
pdf = pd.merge(pdf, meta.set_index('station_id'), left_index=True, right_index=True)

fig, ax = basin_figure(width=8, height=8)

era_mean['t2m'].plot(ax=ax, cmap='magma',
                  transform=ccrs.PlateCarree(),
                  vmin=25, vmax=34,
                  cbar_kwargs={'label': r'mean $\mathrm{T_{max}}$ ($^\circ$C)',
                               'pad': 0.02,
                               'shrink': 0.8})
# plot basin outline
AMAZON_BASIN.boundary.plot(ax=ax, edgecolor='grey', linewidth=1, zorder=10)

# plot stations
ax.scatter(pdf['lon'], pdf['lat'], c=pdf['obs_mean'],
                 cmap='magma', vmin=zz_vmin, vmax=zz_vmax, s=66, 
                 edgecolor='black', linewidth=0.5, zorder=11)
ax.set_title('')

fig.savefig(FIGPATH + 'amazon_basin_era_tmax_with_stations.png', dpi=400, bbox_inches='tight', transparent=True)

#%% elevation

fig, ax = basin_figure(width=10, height=10)
elev.plot(ax=ax, cmap='terrain', vmin=0, vmax=3000,
          transform=ccrs.PlateCarree(), add_colorbar=False)
fig.savefig(FIGPATH + 'amazon_basin_elevation.png', dpi=400, 
            bbox_inches='tight', transparent=True)

#%%

isd = pdf.loc[pdf.data_source == 'ISD']
inmet = pdf.loc[pdf.data_source == 'INMET']

fig, ax = basin_figure(width=7, height=7)


ctx.add_basemap(ax, crs=ccrs.PlateCarree(), source=ctx.providers.Esri.WorldImagery,
                zoom_adjust=2, attribution=False)
# plot stations
ax.scatter(isd['lon'], isd['lat'], s=66, marker='^', edgecolor='white',
                facecolor='orangered', label='automatic',
                  linewidth=0.5, zorder=11)

# plot stations
ax.scatter(inmet['lon'], inmet['lat'], s=66, marker='^', edgecolor='white',
                facecolor='darkorchid', label='conventional',
                transform=ccrs.PlateCarree(),
                  linewidth=0.5, zorder=11)

ax.legend(title='station type', loc='upper center')
fig.savefig(FIGPATH + 'amazon_basin_station_types.png', dpi=400, 
            bbox_inches='tight', transparent=True)

#%%
fig, ax = basin_figure(width=10, height=10)
grf_tmax_mean['tmax'].plot(ax=ax, cmap='magma', vmin=25, vmax=34,
          transform=ccrs.PlateCarree(), add_colorbar=False,
            alpha=grf_tmax_mean['tmax'].notnull())
fig.savefig(FIGPATH + 'amazon_basin_grf_tmax.png', dpi=400, 
            bbox_inches='tight', transparent=True)

#%%

SLICER = {'lat': slice(-11.27, -11.235), 
          'lon': slice(-59.18, -59.14)}


fig, ax = plt.subplots(figsize=(6,6))

t2m = grf_tmax_mean['tmax'].loc[SLICER]
im = t2m.values
ax.imshow(im, cmap='magma')
# add colorbar
cbar = plt.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04,
                    label=r'$\mathrm{T_{max}}$ ($^\circ$C)')

# add 3x3 box to centre to represent MWA
for i in range(3):
    for j in range(3):
        ax.add_patch(plt.Rectangle((i+.5, j+.5), 1, 1, fill=False, edgecolor='white', linewidth=2))
        
# no ticks or ticklables
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel('')
ax.set_ylabel('')

fig.savefig(FIGPATH + 'grf_tmax_MWAdemo.png', dpi=400, bbox_inches='tight', transparent=True)
#%%




fig, ax = plt.subplots(figsize=(6,6))

t2m = cc[0].loc[SLICER]
im = t2m.values
ax.imshow(im, vmin=0, vmax=100,
          cmap='Greens')

cbar = plt.colorbar(ax.images[0], ax=ax, fraction=0.046, pad=0.04,
                    label='canopy cover (%)')

# add 3x3 box to centre to represent MWA
for i in range(3):
    for j in range(3):
        ax.add_patch(plt.Rectangle((i+.5, j+.5), 1, 1, fill=False, edgecolor='white', linewidth=2))
        
# no ticks or ticklables
ax.set_xticks([])
ax.set_yticks([])
ax.set_xlabel('')
ax.set_ylabel('')
fig.savefig(FIGPATH + 'canopy_cover_MWAdemo.png', dpi=400, bbox_inches='tight', transparent=True)

#%%


start = 2250
area_slice = slice(start, start+5)


fig, ax = plt.subplots(figsize=(6,6))

t2m = cc[0].loc[SLICER]
t2m.plot.imshow(ax=ax, cmap='Greens', vmin=0, vmax=100, add_colorbar=False, alpha=0)
ctx.add_basemap(ax, crs=ccrs.PlateCarree(), source=ctx.providers.Esri.WorldImagery,
                zoom_adjust=0, attribution=False)

# use axis coordinates to add the same box
for i in range(3):
    for j in range(3):
        ax.add_patch(plt.Rectangle(((i+1)/5, (j+1)/5), 1/5, 1/5, fill=False, edgecolor='white', linewidth=2,
                                   transform=ax.transAxes))
fig.savefig(FIGPATH + 'satellite_MWAdemo_satellite.png', dpi=400, bbox_inches='tight', transparent=True)