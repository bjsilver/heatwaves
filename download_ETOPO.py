#%% 
import os
import rioxarray as rxr
import xarray as xr
import requests
from constants import AREA_BBOX, HANSEN_DIR, STORAGE_DIR, LAT_CHUNK_SIZE, LON_CHUNK_SIZE
import xesmf as xe
from dask.diagnostics import ProgressBar
from ufuncs import local_cluster

ETOPO_URL_BASE = 'https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/15s/15s_surface_elev_gtif/'
OUTPUT_DIR = '/uolstore/Research/b/b0256/Users/earbsi/elevation/etopo/'

# round to nearest 15
def round_down_to(x, base=15):
    return base * (x // base)

def get_etopo_fpaths():
    westlimit, eastlimit = AREA_BBOX['westlimit'], AREA_BBOX['eastlimit']
    tile_lons = []
    tile_westlimit = round_down_to(westlimit, 15)
    while tile_westlimit < eastlimit:
        tile_lons.append(tile_westlimit)
        tile_westlimit += 15

    southlimit, northlimit = AREA_BBOX['southlimit'], AREA_BBOX['northlimit']
    tile_lats = []
    tile_southlimit = round_down_to(southlimit, 15)
    while tile_southlimit < northlimit:
        tile_lats.append(tile_southlimit)
        tile_southlimit += 15

    etopo_fpaths = []
    for lat in tile_lats:
        for lon in tile_lons:
            lat_str = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
            lon_str = f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            etopo_fname = f'ETOPO_2022_v1_15s_{lat_str}{lon_str}_surface.tif'
            etopo_fpaths.append(etopo_fname)

    return etopo_fpaths

def download_etopo_tile(etopo_fpaths, output_dir):
    for etopo_fname in etopo_fpaths:
        url = ETOPO_URL_BASE + etopo_fname
        output_path = output_dir + etopo_fname
        if os.path.exists(output_path):
            print(f"{etopo_fname} already exists. Skipping download.")
            continue
        print(f"Downloading {url} to {output_path}...")
        response = requests.get(url)
        if response.status_code == 200:
            with open(output_path, 'wb') as f:
                f.write(response.content)
            print(f"Downloaded {etopo_fname} successfully.")
        else:
            print(f"Failed to download {etopo_fname}. Status code: {response.status_code}")


def regrid_etopo():
    etopo = xr.open_mfdataset(OUTPUT_DIR + 'ETOPO_2022_v1_15s_*_surface.tif', combine='by_coords')
    da = etopo['band_data'].squeeze(dim='band', drop=True)
    da = da.rename({'x': 'lon', 'y': 'lat'})
    # reverse lat dimension to be ascending
    da = da.sortby('lat', ascending=True)

    template = xr.open_zarr(HANSEN_DIR+'hansen_tc_2000_2024_rechunked.zarr')
    template = template.isel(time=0)

    # slice da by template limits
    da = da.sel(lat=slice(template.lat.min()-.1, template.lat.max()+.1),
                lon=slice(template.lon.min()-.1, template.lon.max()+.1))

    # create and save regridder weights
    if not os.path.exists(STORAGE_DIR+"../elevation/etopo/orig_resolution_regridded/elevation_regrid_weights.nc"):
        regridder = xe.Regridder(da, template, "bilinear", reuse_weights=False)
        regridder.to_netcdf(STORAGE_DIR+"../elevation/etopo/orig_resolution_regridded/elevation_regrid_weights.nc")
    else:
        regridder = xe.Regridder(da, template, "bilinear", weights=STORAGE_DIR+"../elevation/etopo/orig_resolution_regridded/elevation_regrid_weights.nc")

    regridded_da = regridder(da)
    regridded_da = regridded_da.chunk({'lat':LAT_CHUNK_SIZE, 'lon':LON_CHUNK_SIZE})
    regridded_da.to_zarr(STORAGE_DIR+"../elevation/etopo/orig_resolution_regridded/elevation_regridded.zarr", mode='w', consolidated=True)

#%%
if __name__ == "__main__":
    fpaths = get_etopo_fpaths()
    download_etopo_tile(fpaths, OUTPUT_DIR)
    with local_cluster(n_workers=16,
                       processes=True, memory_limit='20GB') as cluster:
        regrid_etopo()