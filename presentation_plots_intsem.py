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
import io
from tqdm import tqdm
import numpy as np
import cartopy.feature as cf
import os
from ufuncs import get_amazon_basin_mask 
from mwa import _load_canopy_cover_and_loss
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
import subprocess
import shutil
import pandas as pd
from obs_data import get_harmonised_data
from grf_evaluation import retrieve_pickled_results, interpolate_zz_to_stations, merge_interped_into_df, calc_evaluation_metrics, format_evaluation_plot_ax
from pyproj import Geod


ASLICE = dict(lat=slice(-11.5, -9.5), lon=slice(-64.5, -62.5))
AMAZON_BASIN = get_amazon_basin_mask(buffer_km=0)['vector'].to_crs(ccrs.PlateCarree())

FIGPATH = FIGDIR + 'presentation_plots_intsem/'


def basin_figure(figsize=(12, 12)):
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={'projection': ccrs.PlateCarree()})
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

def add_scale_bar(ax, length_km=1, location=(0.05, 0.05), color='white'):
    """Add an approximate east-west scale bar to a PlateCarree map.

    Location is in axes coordinates. Set the map's final extent before calling.
    """
    west, east, south, north = ax.get_extent(crs=ccrs.PlateCarree())
    lon = west + location[0] * (east - west)
    lat = south + location[1] * (north - south)
    end_lon, _, _ = Geod(ellps='WGS84').fwd(lon, lat, 90, length_km * 1000)
    ax.plot([lon, end_lon], [lat, lat], color=color, linewidth=2,
            marker='|', markersize=8, markeredgewidth=2,
            transform=ccrs.PlateCarree(), zorder=10)
    ax.annotate(f'{length_km:g} km', xy=((lon + end_lon) / 2, lat),
                xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                xytext=(0, 5), textcoords='offset points',
                fontsize=24, fontweight='bold',
                
                ha='center', va='bottom', color=color, zorder=10)


def save_pixels_clean(fig, ax, da, path, scale_bar_km=None, **kwargs):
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
    if scale_bar_km is not None:
        add_scale_bar(ax, length_km=scale_bar_km)
    fig.savefig(path, dpi=400, bbox_inches='tight', pad_inches=0, **kwargs)

# load data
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

elev = xr.open_dataset(ELEV_PATH)['elevation']
all_obs, meta, _ = get_harmonised_data()

def get_eval_df():
    df = retrieve_pickled_results(sdir='gam_noelev', model_type='rf')
    df = df.rename({'pred':'grf'}, axis=1)

    zz_interped = interpolate_zz_to_stations(meta, recompute=False) / 10
    era_interped = xr.open_zarr(STORAGE_DIR+'regridded/era5_t2m_dailymax_interped_obs.zarr')['t2m'] - 273.15
    df = merge_interped_into_df(df, zz_interped, 'zz').dropna()
    df = merge_interped_into_df(df, era_interped, 'era').dropna()
    return df, zz_interped

edf, zz_interped = get_eval_df()

#%% basin outline
fig, ax = basin_figure()
# plot basin boundary 
AMAZON_BASIN.boundary.plot(ax=ax, color='white', linewidth=2, zorder=10, label='Amazon Basin boundary')
fig.savefig(FIGPATH + 'amazon_basin_boundary.svg', dpi=400, bbox_inches='tight', transparent=True)

#%% satellite imagery
fig, ax = basin_figure()
ctx.add_basemap(ax, crs=ccrs.PlateCarree(), source=ctx.providers.Esri.WorldImagery,
                zoom_adjust=2)
fig.savefig(FIGPATH + 'amazon_basin_satellite.png', dpi=400, bbox_inches='tight', transparent=True)

#%% lst figure
fig, ax = basin_figure()
vmin = lst_mean['LST'].quantile(0.01).compute().item()
vmax = lst_mean['LST'].quantile(0.99).compute().item()
lst_plot = lst_mean['LST'].plot(ax=ax, cmap='plasma', add_colorbar=False, 
                     transform=ccrs.PlateCarree(), 
                     alpha=lst_mean['LST'].notnull(),
                     vmin=vmin, vmax=vmax)

ax.set_title('')
ax.set_extent([AMAZON_BASIN.total_bounds[0]-1, AMAZON_BASIN.total_bounds[2]+1,
                AMAZON_BASIN.total_bounds[1]-1, AMAZON_BASIN.total_bounds[3]+1], crs=ccrs.PlateCarree())

fig.savefig(FIGPATH + 'amazon_basin_lst.png', dpi=400, bbox_inches='tight', transparent=True)
#%% plot lst colorbar separately
cbar_fig, cbar_ax = plt.subplots(figsize=(.5, 6))
cbar = cbar_fig.colorbar(ScalarMappable(norm=lst_plot.norm, cmap=lst_plot.cmap),
                         cax=cbar_ax)
cbar.set_label('LST [°C]')
cbar_fig.savefig(FIGPATH + 'amazon_basin_lst_colorbar.png', dpi=400, bbox_inches='tight',
                  transparent=True, facecolor='none')

#%% aslice box
fig, ax = basin_figure()
# plot a white rectangle for the aslice box
from matplotlib.patches import Rectangle
rect = Rectangle((ASLICE['lon'].start, ASLICE['lat'].start), 
                  ASLICE['lon'].stop - ASLICE['lon'].start, ASLICE['lat'].stop - ASLICE['lat'].start, 
                  linewidth=2, edgecolor='white', facecolor='none', zorder=10, label='ASLICE box')
ax.add_patch(rect)
fig.savefig(FIGPATH + 'amazon_basin_aslice_box.svg', dpi=400, bbox_inches='tight', transparent=True)

#%% satellite imagery with aslice box
fig, ax = aslice_figure()
ctx.add_basemap(ax, crs=ccrs.PlateCarree(), source=ctx.providers.Esri.WorldImagery,
                zoom_adjust=2)
fig.savefig(FIGPATH + 'amazon_basin_aslice_satellite.png', dpi=400, bbox_inches='tight', transparent=True)

#%% make gif of cc loss over time



# Red colormap with opacity increasing from 0 to 100
colors = [(1, 0, 0, 0), (1, 0, 0, 1)]
cm = LinearSegmentedColormap.from_list('transparent_red', colors, N=256)

cc_loss_aslice = cc_loss.loc[ASLICE]
vmin, vmax = 0, 100

os.makedirs(FIGPATH + 'tmp', exist_ok=True)

# Download satellite imagery once
west, east = ASLICE['lon'].start, ASLICE['lon'].stop
south, north = ASLICE['lat'].start, ASLICE['lat'].stop

satellite, sat_extent = ctx.bounds2img(
    west, south, east, north,
    zoom='auto',
    source=ctx.providers.Esri.WorldImagery,
    ll=True,
    zoom_adjust=2
)
#%%
# Initialise figure
fig, ax = aslice_figure()
images = []

for year in tqdm(range(2003, 2021), desc='Generating frames'):
    ax.clear()

    # Set geographic extent
    ax.set_extent([west, east, south, north], crs=ccrs.PlateCarree())

    # Add satellite imagery in Web Mercator projection
    ax.imshow(satellite, extent=sat_extent,
              transform=ccrs.epsg(3857), origin='upper',
              interpolation='bilinear', zorder=0)

    # Add canopy loss overlay
    da = cc_loss_aslice.sel(year=year)
    da.plot(ax=ax, cmap=cm, add_colorbar=False,
            transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax,
            zorder=1)

    # Add year label
    ax.text(0.5, 0.05, str(year), transform=ax.transAxes,
            fontsize=30, color='white', ha='center', va='bottom',
            zorder=2, fontweight='bold')
    ax.set_title('')

    # Save frame
    png_path = STORAGE_DIR + 'tmp' + f'/cc_loss_{year}.png'
    fig.savefig(png_path, dpi=250, bbox_inches='tight',
                pad_inches=0,
                facecolor='none', transparent=True)



cmd = [
    'ffmpeg', '-y',
    '-framerate', '2',
    '-start_number', '2003',
    '-i', STORAGE_DIR + 'tmp/cc_loss_%4d.png',
    '-vf', 'scale=1920:1920:force_original_aspect_ratio=decrease,'
           'pad=ceil(iw/2)*2:ceil(ih/2)*2,'
           'tpad=stop_mode=clone:stop_duration=1',
    '-c:v', 'libx264',
    '-preset', 'medium',
    '-crf', '23',
    '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart',
    FIGPATH + 'cc_loss.mp4'
]

subprocess.run(cmd, check=True)

#%% cc animation (not loss just cover)
fig, ax = aslice_figure()
images = []

for year in tqdm(range(2003, 2021), desc='Generating frames'):
    ax.clear()

    # Add canopy loss overlay
    da = cc.loc[ASLICE].sel(year=year)
    da.plot(ax=ax, cmap='Greens', add_colorbar=False,
            transform=ccrs.PlateCarree(), vmin=0, vmax=100,
            zorder=1)

    # Add year label
    ax.text(0.1, 0.05, str(year), transform=ax.transAxes,
            fontsize=30, color='white', ha='center', va='bottom',
            zorder=2, fontweight='bold')
    ax.set_title('')

    # Save frame
    png_path = STORAGE_DIR + 'tmp' + f'/cc_loss_{year}.png'
    fig.savefig(png_path, dpi=250, bbox_inches='tight',
                pad_inches=0,
                facecolor='none', transparent=True)

cmd = [
    'ffmpeg', '-y',
    '-framerate', '2',
    '-start_number', '2003',
    '-i', STORAGE_DIR + 'tmp/cc_loss_%4d.png',
    '-vf', 'scale=1920:1920:force_original_aspect_ratio=decrease,'
           'pad=ceil(iw/2)*2:ceil(ih/2)*2,'
           'tpad=stop_mode=clone:stop_duration=1',
    '-c:v', 'libx264',
    '-preset', 'medium',
    '-crf', '23',
    '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart',
    FIGPATH + 'cc.mp4'
]

subprocess.run(cmd, check=True)

#%% colorbar for cc
cbar_fig, cbar_ax = plt.subplots(figsize=(.5, 6))
cbar = cbar_fig.colorbar(ScalarMappable(norm=Normalize(vmin=0, vmax=100), cmap='Greens'),
                         cax=cbar_ax)
cbar.set_label('canopy cover [%]')
cbar_fig.savefig(FIGPATH + 'cc_colorbar.png', dpi=400, bbox_inches='tight',
                 transparent=True, facecolor='none')

#%% plot asliced area
fig, ax = aslice_figure()
cc_aslice = cc.loc[ASLICE].loc[{'year': 2010}]
vmin, vmax = 0, 100
cc_aslice.plot(ax=ax, cmap='Greens', add_colorbar=False,
               transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax)
save_pixels_clean(fig, ax, cc_aslice, FIGPATH + 'amazon_basin_aslice_cc.png',
                  scale_bar_km=30)

#%%
fig, ax = aslice_figure()
lst_aslice = lst.loc[ASLICE].loc[{'time': slice('2010-01-01', '2010-12-31')}].mean('time').compute()
vmin, vmax = 25, 33
lst_aslice.plot(ax=ax, cmap='plasma', add_colorbar=False,
                transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax)

save_pixels_clean(fig, ax, lst_aslice, FIGPATH + 'amazon_basin_aslice_lst.png',
                  scale_bar_km=30)


#%% lst colorbar
cbar_fig, cbar_ax = plt.subplots(figsize=(.25, 3))
cbar = cbar_fig.colorbar(ScalarMappable(norm=Normalize(vmin=25, vmax=33), cmap='plasma'),
                         cax=cbar_ax)
cbar.set_label('Land Surface Temperature [°C]')
cbar_fig.savefig(FIGPATH + 'lst_colorbar.png', dpi=400, bbox_inches='tight',
                 transparent=True, facecolor='none')

#%%
fig, ax = aslice_figure()
grf_aslice = grf_tmax.loc[ASLICE].loc[{'time': slice('2010-01-01', '2010-12-31')}].mean('time').compute()
vmin, vmax = 27, 33.3
grf_aslice.plot(ax=ax, cmap='magma', add_colorbar=False,
                transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax)
save_pixels_clean(fig, ax, grf_aslice, FIGPATH + 'amazon_basin_aslice_grftmax.png')

#%% coarsened versions
fig, ax = aslice_figure()
cc_aslice = cc.loc[ASLICE].loc[{'year': 2010}]
cc_coarse = _coarsen_mean_min_valid(cc_aslice, 8)
vmin, vmax = 0, 100
cc_coarse.plot(ax=ax, cmap='Greens', add_colorbar=False,
               transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax)
save_pixels_clean(fig, ax, cc_coarse, FIGPATH + 'amazon_basin_aslice_cc_coarse8.png',
                  transparent=True, scale_bar_km=30)

fig, ax = aslice_figure()
lst_aslice = lst.loc[ASLICE].loc[{'time': slice('2010-01-01', '2010-12-31')}].mean('time').compute()
lst_coarse = _coarsen_mean_min_valid(lst_aslice, 8)
vmin, vmax = 25, 33
lst_coarse.plot(ax=ax, cmap='plasma', add_colorbar=False,
                transform=ccrs.PlateCarree(), vmin=vmin, vmax=vmax)
save_pixels_clean(fig, ax, lst_coarse, FIGPATH + 'amazon_basin_aslice_lst_coarse8.png',
                  transparent=True, scale_bar_km=30)



#%% moving-box mp4s: canopy cover and LST on a grid of real (optionally coarsened) pixels
def central_block(da, n, center=None):
    """n x n pixels of ASLICE, with lat ascending (row 0 = south).

    center: (lat, lon) in degrees to centre the block on, snapped to the nearest pixel and
    shifted if needed to stay inside ASLICE. None centres the block in ASLICE.
    """
    da = da.loc[ASLICE].sortby('lat')
    assert da.sizes['lat'] >= n and da.sizes['lon'] >= n, f'ASLICE has fewer than {n} pixels'
    if center is None:
        j0 = (da.sizes['lat'] - n) // 2
        i0 = (da.sizes['lon'] - n) // 2
    else:
        clat, clon = center
        j0 = int(np.abs(da['lat'].values - clat).argmin()) - n // 2
        i0 = int(np.abs(da['lon'].values - clon).argmin()) - n // 2
        j0 = min(max(j0, 0), da.sizes['lat'] - n)
        i0 = min(max(i0, 0), da.sizes['lon'] - n)
    return da.isel(lat=slice(j0, j0 + n), lon=slice(i0, i0 + n)).compute()


def render_moving_box_mp4(block, name, cmap, vmin, vmax, box_positions, fps=12, dpi=100):
    """Draw the pixel block once, then move the 3x3 window over it and encode an mp4."""
    frame_dir = STORAGE_DIR + f'tmp/{name}/'
    shutil.rmtree(frame_dir, ignore_errors=True)
    os.makedirs(frame_dir)

    lons, lats = block['lon'].values, block['lat'].values
    dx, dy = abs(lons[1] - lons[0]), abs(lats[1] - lats[0])

    fig = plt.figure(figsize=(8, 8), facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1], projection=ccrs.PlateCarree())
    ax.spines['geo'].set_visible(False)
    ax.set_extent([lons.min() - dx/2, lons.max() + dx/2,
                   lats.min() - dy/2, lats.max() + dy/2], crs=ccrs.PlateCarree())
    ax.pcolormesh(lons, lats, block.values, cmap=cmap, vmin=vmin, vmax=vmax,
                  shading='nearest', edgecolors=(1, 1, 1, 0.35), linewidth=0.3,
                  transform=ccrs.PlateCarree())

    def window_cells(i, j, **kwargs):
        # outline every pixel of the 3x3 window centred on pixel (i, j)
        return [plt.Rectangle((lons[i + ii] - dx/2, lats[j + jj] - dy/2), dx, dy, fill=False,
                              transform=ccrs.PlateCarree(), **kwargs)
                for ii in range(-1, 2) for jj in range(-1, 2)]

    for n, (i, j) in enumerate(tqdm(box_positions, desc=name)):
        # white halo underneath a black line keeps the box visible on any colour
        patches = (window_cells(i, j, edgecolor='white', linewidth=5, zorder=10)
                   + window_cells(i, j, edgecolor='black', linewidth=2, zorder=11))
        for patch in patches:
            ax.add_patch(patch)
        fig.savefig(frame_dir + f'{n:04d}.png', dpi=dpi)
        for patch in patches:
            patch.remove()
    plt.close(fig)

    subprocess.run([
        'ffmpeg', '-y',
        '-framerate', str(fps),
        '-i', frame_dir + '%04d.png',
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
        '-c:v', 'libx264',
        '-preset', 'medium',
        '-crf', '23',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        FIGPATH + f'{name}.mp4',
    ], check=True)
    shutil.rmtree(frame_dir, ignore_errors=True)


def paired_results_path(coarsen_factor):
    root = '/uolstore/Research/b/b0256/Users/earbsi/heatwaves/mwa_results/paired_cache/'
    if coarsen_factor and coarsen_factor > 1:
        return root + f'lst_annual_mean_vs_cc_coarsened{coarsen_factor}_mwa_members_parquet/data.parquet'
    return root + 'lst_annual_mean_vs_cc_mwa_members_parquet/data.parquet'


def render_line_graph_mp4(block, name, coarsen_factor, comp_year, box_positions, fps=12, dpi=150):
    """One frame per window position (same order as the box videos), plotting a pixel
    only if it is in the paired results."""
    df = pd.read_parquet(paired_results_path(coarsen_factor))
    indexer = (df.lat >= ASLICE['lat'].start) & (df.lat <= ASLICE['lat'].stop) & (df.lon >= ASLICE['lon'].start) & (df.lon <= ASLICE['lon'].stop)
    indexer = indexer & (df.year == str(comp_year))
    df = df.loc[indexer]

    frame_dir = STORAGE_DIR + f'tmp/{name}/'
    shutil.rmtree(frame_dir, ignore_errors=True)
    os.makedirs(frame_dir)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.set_xlim(df['ind_diff'].min(), df['ind_diff'].max())
    ax.set_ylim(df['dep_diff'].min(), df['dep_diff'].max())
    ax.set_xlabel('Canopy cover difference (%)')
    ax.set_ylabel('LST difference (°C)')
    ax.grid(True, linestyle='--', alpha=0.5)
    fig.patch.set_facecolor("#FCF6D0")
    # fixed layout (no bbox_inches='tight') so every frame has identical dimensions
    fig.tight_layout()

    for n, (i, j) in enumerate(tqdm(box_positions, desc=name)):
        lat, lon = block['lat'].values[j], block['lon'].values[i]
        sr = df.loc[(df.lat == lat) & (df.lon == lon)]
        if not sr.empty:
            ax.scatter(sr['ind_diff'], sr['dep_diff'], color='firebrick', s=10)
        fig.savefig(frame_dir + f'{n:04d}.png', dpi=dpi)
    plt.close(fig)

    subprocess.run([
        'ffmpeg', '-y',
        '-framerate', str(fps),
        '-i', frame_dir + '%04d.png',
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
        '-c:v', 'libx264',
        '-preset', 'medium',
        '-crf', '20',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        FIGPATH + f'{name}.mp4',
    ], check=True)
    shutil.rmtree(frame_dir, ignore_errors=True)


def make_moving_box_videos(coarsen_factor, grid_size, center=None, comp_year=2003, fps=12, dpi=100):
    """Make the cc, LST and line-graph mp4s on a grid_size x grid_size block of pixels.

    All three have one frame per window position, so they stay in sync.

    coarsen_factor: pixels are coarsened by this factor first (None or 1 = native pixels).
    center: (lat, lon) in degrees to centre the block on; None = middle of ASLICE.
    Returns the (cc, lst) pixel blocks that were animated.
    """
    margin = 1  # window is 3x3, so its centre stays one pixel in from the edge
    cc_in = cc.sel(year=comp_year)
    lst_in = lst.loc[{'time': slice(f'{comp_year}-01-01', f'{comp_year}-12-31')}].mean('time')
    if coarsen_factor and coarsen_factor > 1:
        cc_in = _coarsen_mean_min_valid(cc_in, coarsen_factor)
        lst_in = _coarsen_mean_min_valid(lst_in, coarsen_factor)

    cc_block = central_block(cc_in, grid_size, center)
    lst_block = central_block(lst_in, grid_size, center)

    # cc and lst share the same grid, so one set of window positions serves both
    box_positions = [(i, j)
                     for j in range(grid_size - margin - 1, margin - 1, -1)
                     for i in range(margin, grid_size - margin)]
    print(f'{grid_size}x{grid_size} pixels, {len(box_positions)} window positions')

    suffix = f'_c{coarsen_factor}' if coarsen_factor and coarsen_factor > 1 else ''
    render_moving_box_mp4(cc_block, f'amazon_basin_aslice_cc_box{suffix}', cmap='Greens',
                          vmin=0, vmax=100, box_positions=box_positions, fps=fps, dpi=dpi)
    render_moving_box_mp4(lst_block, f'amazon_basin_aslice_lst_box{suffix}', cmap='plasma',
                          vmin=25, vmax=33, box_positions=box_positions, fps=fps, dpi=dpi)
    render_line_graph_mp4(cc_block, f'line_graph{suffix}', coarsen_factor, comp_year,
                          box_positions, fps=fps)
    return cc_block, lst_block



# cc_block, lst_block = make_moving_box_videos(8, 32, fps=18, comp_year=2010)  # centre on the middle of the ASLICE box
cc_block, lst_block = make_moving_box_videos(None, 32, fps=18, center=(-9.8, -63.35), comp_year=2010)  # centre on the middle of the ASLICE box

#%% ZZ Tmax
fig, ax = basin_figure(figsize=(6,6))
zz_tmax_mean['Ta_TMAX'].plot(ax=ax, cmap='magma', vmin=25, vmax=34,
          transform=ccrs.PlateCarree(),
          cbar_kwargs={'label': '°C',
                       'shrink': 0.5, 'pad': 0.02},
            alpha=zz_tmax_mean['Ta_TMAX'].notnull())
fig.savefig(FIGPATH + 'amazon_basin_zz_tmax.png', dpi=400, 
            bbox_inches='tight', transparent=True)

#%% Elevation plot
fig, ax = basin_figure(figsize=(6,6))
elev.plot(ax=ax, cmap='terrain', vmin=0, vmax=3000,
          transform=ccrs.PlateCarree(),
          cbar_kwargs={'label': 'm',
                       'shrink': 0.5, 'pad': 0.02},
            alpha=elev.notnull())
fig.savefig(FIGPATH + 'amazon_basin_elevation.png', dpi=400, 
            bbox_inches='tight', transparent=True)

#%% plot grf_mean 
fig, ax = basin_figure(figsize=(6,6))
grf_tmax_mean['tmax'].plot(ax=ax, cmap='magma', vmin=25, vmax=34,
          transform=ccrs.PlateCarree(),
          cbar_kwargs={'label': '°C',
                       'shrink': 0.5, 'pad': 0.02},
            alpha=grf_tmax_mean['tmax'].notnull())
fig.savefig(FIGPATH + 'amazon_basin_grf_tmax.png', dpi=400, 
            bbox_inches='tight', transparent=True)

#%%

def basin_station_plot(pdf, suffix=''):
    # pdf = df.mean()
    # pdf.name = 'obs_mean'
    # pdf = pd.merge(pdf, meta.set_index('station_id'), left_index=True, right_index=True)

    isd = pdf.loc[pdf.data_source == 'ISD']
    inmet = pdf.loc[pdf.data_source == 'INMET']

    fig, ax = basin_figure(figsize=(6,6))


    ctx.add_basemap(ax, crs=ccrs.PlateCarree(), source=ctx.providers.Esri.WorldImagery,
                    zoom_adjust=2, attribution=False)

    # add basin boundary
    AMAZON_BASIN.boundary.plot(ax=ax, edgecolor='white', linewidth=1, zorder=10)

    # plot stations
    ax.scatter(isd['lon'], isd['lat'], s=66, marker='^', 
                    facecolor='orangered', label='automatic',
                    linewidth=0.5, zorder=11)

    # plot stations
    ax.scatter(inmet['lon'], inmet['lat'], s=66, marker='^',
                    facecolor='darkorchid', label='conventional',
                    transform=ccrs.PlateCarree(),
                    linewidth=0.5, zorder=11)

    ax.legend(title='station type', loc='lower left')
    fig.savefig(FIGPATH + f'amazon_basin_station{suffix}.png', dpi=400, 
                bbox_inches='tight', transparent=True)

basin_station_plot(pdf=meta, suffix='_types')

#%%



#%%


def evaluation_plot(df, x_name, y_name, title, sfname,
                    text_loc=(0.05, 0.95), dpi=150, point_col='black',
                    alpha=1, point_n_threshold=20000):

    x, y = df[x_name], df[y_name]
    # plot a density scatter plot of tmax_observed vs tmax_predicted
    fig, ax = plt.subplots(figsize=(6, 6))

    if len(x) < point_n_threshold:
        ax.plot(x, y, 'o', color=point_col, markersize=4, alpha=alpha)
    else:
        # plot a 2D histogram of tmax_observed vs tmax_predicted
        heatmap, xedges, yedges = np.histogram2d(x, y, bins=50)
        heatmap = np.where(heatmap == 0, np.nan, heatmap)
        extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

        ax.imshow(heatmap.T, extent=extent, origin='lower', cmap='magma',
                vmin=0, vmax=np.nanpercentile(heatmap, 99))

    
    rmse, mae, r2, nmb = calc_evaluation_metrics(x, y)
    format_evaluation_plot_ax(ax, df)

    # plot a text box with the RMSE, MAE, R2, and NMB values
    textstr = '\n'.join((
        f'RMSE: {rmse:.2f} °C',
        f'MAE: {mae:.2f} °C',
        f'R²: {r2:.2f}',
        f'NMB: {nmb:.2%}'
    ))
    props = dict(boxstyle='round', facecolor='white', alpha=1)
    ax.text(text_loc[0], text_loc[1], textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', bbox=props)

    heatmap, xedges, yedges = np.histogram2d(x, y, bins=50)
    heatmap = np.where(heatmap == 0, np.nan, heatmap)
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

    # transparent background
    fig.patch.set_alpha(0)
    # but give axis patch a white background so the text box is readable
    ax.patch.set_facecolor('lightgrey')
    ax.set_title(title)
    fig.savefig(FIGPATH + sfname+'.png', dpi=300, bbox_inches='tight',
                facecolor='none')






#%%
zz_interped_df = zz_interped.to_pandas()
# convert cftime index to normal datetime
zz_interped_df.index = [pd.Timestamp(year=t.year, month=t.month, day=t.day) for t in zz_interped_df.index]
#stack
zz_interped_df = zz_interped_df.stack()
zz_interped_df.name = 'zz'
cdf = zz_interped_df.to_frame()
obs_stacked = all_obs.stack()
obs_stacked.name = 'obs'
# merge the two dataframes on the index (date, station_id)
cdf['obs'] = obs_stacked
cdf.index.names = ['time', 'station_id']
# swap multindex level order
cdf = cdf.reorder_levels(['station_id', 'time'])

evaluation_plot(cdf.dropna(), 'obs', 'zz',
                title='',
                sfname='evaluation_obs_vs_zz_all.png')
basin_station_plot(pdf=meta.set_index('station_id').loc[cdf.dropna().index.get_level_values('station_id').unique()], suffix='_evaluation_obs_vs_zz_all')


#%% < 750m only
station_elev = xr.open_zarr(STORAGE_DIR+'elevation/elev_interped_obs.zarr')['elevation'].compute()
CUTOFF = 1000
elev_in  = station_elev.where(station_elev < CUTOFF).dropna(dim='station').station.values
cdf_elev_in = cdf.loc[elev_in]

evaluation_plot(cdf_elev_in.dropna(), 'obs', 'zz',
                title=f'',
                sfname=f'evaluation_obs_vs_zz_elev<{CUTOFF}.png')   



basin_station_plot(pdf=meta.set_index('station_id').loc[cdf_elev_in.dropna().index.get_level_values('station_id').unique()], suffix='_evaluation_obs_vs_zz_elev<750m')


#%% basin + elev cutoff


in_basin = meta.to_crs('EPSG:4326').geometry.within(AMAZON_BASIN.to_crs('EPSG:4326').geometry.unary_union)
# basin_station_plot(pdf=meta.loc[in_basin], suffix='_basin_only')
basin_station_ids = meta.loc[in_basin, 'station_id']
station_mask = cdf_elev_in.index.get_level_values('station_id').isin(basin_station_ids)
edf_in = cdf_elev_in.loc[station_mask].dropna()
evaluation_plot(edf_in,
                'obs', 'zz', 
                title='',
                sfname='evaluation_obs_vs_zz_basin_only.png')

basin_station_plot(pdf=meta.set_index('station_id').loc[edf_in.index.get_level_values('station_id').unique()], suffix='_evaluation_obs_vs_zz_basin_only')

#%%
tseries_data = edf_in.groupby('time').mean()
tseries_data_smoothed = tseries_data.rolling(30, center=True).mean()
fig, ax = plt.subplots(figsize=(6, 3), dpi=300)
ax.plot(tseries_data.index, tseries_data['obs'], label='', color='black', alpha=0.3,
        lw=0.7)
ax.plot(tseries_data.index, tseries_data['zz'], label='', color='red', alpha=0.3,
        lw=0.7)
ax.plot(tseries_data_smoothed.index, tseries_data_smoothed['obs'], label='weather stations', color='black', alpha=.8,
        lw=1.5)
ax.plot(tseries_data_smoothed.index, tseries_data_smoothed['zz'], label=r'Zhang $et\ al.$ (2022b)', color='red', alpha=.8,
        lw=1.5)
ax.set_xlabel('year')
ax.set_ylabel('Tmax (°C)')
ax.legend()
ylims = ax.get_ylim()
xlims = ax.get_xlim()
# ensure white axis background despite the figure being transparent
ax.patch.set_facecolor('white')
# set xlims to 2003, 2020
ax.set_xlim(pd.Timestamp('2003-01-01'), pd.Timestamp('2020-12-31'))
fig.savefig(FIGPATH + 'evaluation_obs_vs_zz_daily_timeseries.svg', dpi=300, bbox_inches='tight',
            transparent=False, facecolor='none')

#%%



#%% annual mean

edf_in_annual = (edf_in.groupby('station_id')
                 .resample('YS', level='time').mean()
                 .dropna(how='all'))
evaluation_plot(edf_in_annual,
                'obs', 'zz',
                title='', alpha=.4,
                sfname='evaluation_obs_vs_zz_basin_only_annual_mean.png')

tseries_data = edf_in_annual.groupby('time').mean()
fig, ax = plt.subplots(figsize=(6, 3), dpi=300)
ax.plot(tseries_data.index, tseries_data['obs'], label='weather stations', color='black', alpha=.8,
        marker='.', ls='--',
        lw=1.5)
ax.plot(tseries_data.index, tseries_data['zz'], label=r'Zhang $et\ al.$ (2022b)', color='red', alpha=.8,
        lw=1.5, marker='.', ls='--')
ax.set_xlabel('year')
ax.set_ylabel('Tmax (°C)')
ax.legend()
ax.set_xlim(pd.Timestamp('2003-01-01'), pd.Timestamp('2020-12-31'))

fig.savefig(FIGPATH + 'evaluation_obs_vs_zz_annual_mean_timeseries.svg', dpi=300, bbox_inches='tight',
            transparent=False, facecolor='none')



#%%
edf_in = edf.loc[edf.index.get_level_values('station_id').isin(basin_station_ids)].dropna()
edf_in = edf.loc[edf.index.get_level_values('station_id').isin(elev_in)].dropna()
edf_in_annual = (edf_in.groupby('station_id')
                 .resample('YS', level='datetime').mean()
                 .dropna(how='all'))


evaluation_plot(edf_in,
                'obs', 'grf',
                title='', alpha=.05,
                sfname='evaluation_obs_vs_grf_basin_only_daily.png')


evaluation_plot(edf_in,
                'obs', 'zz',
                title='', alpha=.4,
                sfname='evaluation_obs_vs_zz_basin_only_daily.png')

evaluation_plot(edf_in,
                'grf', 'era',
                title='', alpha=.4,
                sfname='evaluation_grf_vs_era_basin_only_daily.png')


evaluation_plot(edf_in_annual,
                'obs', 'grf', 
                title='', alpha=.4,
                sfname='evaluation_obs_vs_grf_basin_only_annual_mean.png')


evaluation_plot(edf_in_annual,
                'obs', 'zz',
                title='', alpha=.4,
                sfname='evaluation_obs_vs_zz_basin_only_annual_mean.png')

evaluation_plot(edf_in_annual,
                'grf', 'era',
                title='', alpha=.4,
                sfname='evaluation_grf_vs_era_basin_only_annual_mean.png')
                
