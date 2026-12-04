#%%
import os
from constants import (
    STORAGE_DIR,
    LST_DIR,
    MGWR_DATA_DIR,
    DATE_SLICE,
    DOY_POOL_WINDOW,
    CLIMATOLOGY_SCORE_THRESHOLD,
    LST_CORRELATION_THRESHOLD,
    ELEVATION_THRESHOLD,
    ERA5_PATH,
    YEAR_RANGE,
    CHIRTS_DIR,
    HANSEN_DIR,
    ELEV_PATH, ELEV_DIR

)
import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
from ufuncs import local_cluster, get_amazon_basin_mask
from pyproj import CRS
import pickle as pkl
import statsmodels.formula.api as smf
import cartopy.crs as ccrs
from obs_data import get_harmonised_data
from glob import glob
from dateutil.relativedelta import relativedelta
from ufuncs import _load_canopy_cover_and_loss
import cftime


def interpolate_to_stations(mdf, data, output_path, chunk=None,
                            expand_dim=None, expand_coord=None):
    """Interpolate station values from their four neighbouring grid cells."""
    if mdf.empty:
        raise ValueError('At least one station is required for interpolation.')

    station = xr.DataArray(mdf['station_id'].values, dims='station')
    lat = xr.DataArray(mdf['lat'].values, dims='station', coords={'station': station})
    lon = xr.DataArray(mdf['lon'].values, dims='station', coords={'station': station})

    indices = {}
    weights = {}
    inside = xr.ones_like(lat, dtype=bool)
    for dim, target in [('lat', lat), ('lon', lon)]:
        grid = data[dim].values
        if len(grid) < 2 or not np.isfinite(grid).all() or len(np.unique(grid)) != len(grid):
            raise ValueError(f'{dim} must contain at least two unique, finite coordinates.')
        if not np.all(np.diff(grid) > 0):
            data = data.sortby(dim)
            grid = data[dim].values
        lower = np.clip(np.searchsorted(grid, target.values, side='right') - 1, 0, len(grid) - 2)
        indices[dim] = xr.DataArray(lower, dims='station', coords={'station': station})
        weights[dim] = (target - grid[lower]) / (grid[lower + 1] - grid[lower])
        inside = inside & (target >= grid[0]) & (target <= grid[-1])

    def corner(lat_offset, lon_offset):
        return data.isel(lat=indices['lat'] + lat_offset,
                         lon=indices['lon'] + lon_offset).drop_vars(['lat', 'lon'])

    wy, wx = weights['lat'], weights['lon']
    interpolated = (
        corner(0, 0) * (1 - wy) * (1 - wx)
        + corner(1, 0) * wy * (1 - wx)
        + corner(0, 1) * (1 - wy) * wx
        + corner(1, 1) * wy * wx
    ).where(inside)
    interpolated = interpolated.assign_coords(lat=lat, lon=lon)
    interpolated.name = data.name
    interpolated.attrs = data.attrs.copy()
    if chunk is None:
        chunk = {'station': -1}
        if 'time' in interpolated.dims:
            chunk['time'] = 30
    interpolated = interpolated.chunk(chunk)

    if expand_dim:
        interpolated = interpolated.expand_dims(expand_dim)
        if expand_coord is not None:
            interpolated = interpolated.assign_coords(expand_coord)

    interpolated.to_zarr(output_path, mode='w')

    return xr.open_dataarray(output_path)

def load_era5():
    era5_paths = [f'{ERA5_PATH}era5_land_t2m_dailymax_{year}.nc' for year in YEAR_RANGE]
    era5 = xr.open_mfdataset(era5_paths, combine='by_coords', parallel=True)['t2m']
    era5 = era5.rename({'longitude': 'lon', 'latitude': 'lat', 'valid_time': 'time'})
    # drop leapdays and replace with cftime index
    era5 = era5.sel(time=~((era5['time.month'] == 2) & (era5['time.day'] == 29)))
    era5 = era5.assign_coords(time=xr.date_range(start=DATE_SLICE.start, end=DATE_SLICE.stop,
                                                freq='D', calendar='noleap'))
    return era5

def load_era5_land():
    era5_paths = glob(f'{ERA5_PATH}era5_land_t2m_hourly_*.nc')
    era5 = xr.open_mfdataset(era5_paths, concat_dim='valid_time', combine='nested')['t2m']
    era5 = era5.sortby('valid_time')
    # convert UTC to local time (UTC-4) and calculate daily max
    era5 = era5.assign_coords(valid_time=era5.valid_time - np.timedelta64(4, 'h'))
    era5_tmax = era5.resample(valid_time='1D').max()
    # drop leapdays and replace with cftime index
    era5_tmax = era5_tmax.sel(valid_time=~((era5_tmax['valid_time.month'] == 2) & (era5_tmax['valid_time.day'] == 29)))
    era5_tmax = era5_tmax.sel(valid_time=slice(DATE_SLICE.start, DATE_SLICE.stop))
    era5_tmax = era5_tmax.assign_coords(valid_time=xr.date_range(start=DATE_SLICE.start, end=DATE_SLICE.stop,
                                                freq='D', calendar='noleap'))
    era5_tmax = era5_tmax.rename({'longitude': 'lon', 'latitude': 'lat', 'valid_time': 'time'})
    return era5_tmax
                             
def load_chirts():
    def _preprocess_chirts(ds):
        filename = ds.encoding['source'].split('/')[-1]
        year, month = filename[:-4].split('_')[2:] 
        start_date = pd.Timestamp(f'{year}-{month}-01')
        end_date = start_date + pd.offsets.MonthEnd(0)
        ds = ds.rename({'band': 'time'})
        ds = ds.assign_coords(time=xr.date_range(start=start_date, end=end_date, freq='D'))
        return ds
    chirts_paths = glob(f'{CHIRTS_DIR}chirts_tmax_*.tif')
    da = xr.open_mfdataset(chirts_paths, concat_dim='time', combine='nested',
                           preprocess=_preprocess_chirts)['band_data']
    da = da.sortby('time')
    da.attrs['long_name'] = 'CHIRTS daily maximum temperature'
    da.name = 'tmax'
    da = da.rename({'x': 'lon', 'y': 'lat'})
    # drop leapdays and replace with cftime index
    da = da.convert_calendar('noleap', use_cftime=True)
    return da

def intepolate_data_to_stations(mdf, recompute=False):

    if recompute:

        # for time_of_day in ['night']:#['day', 'night']:
        #     lst = xr.open_zarr(LST_DIR+f'{time_of_day}/regridded_rechunked.zarr')['LST'] / 10
        #     interpolate_to_stations(
        #         mdf,
        #         lst,
        #         LST_DIR+f'interped/lst_{time_of_day}_interped_obs.zarr',
        #         chunk={'station': -1, 'time': -1},
        #     )

        for res in [10, 20, 40, 80]:        
            lst_filt = xr.open_zarr(LST_DIR+f'day/filtered/LST_bisquare_filtered_{res}px.zarr')['LST'] / 10
            interpolate_to_stations(
                mdf,
                lst_filt,
                LST_DIR+f'interped/lst_day_bisquare_filtered_{res}px_interped_obs.zarr',
                chunk={'station': -1, 'time': -1},
                expand_dim='conv_pixels',
                expand_coord={'conv_pixels': [res]}
            )

        

        # elev = xr.open_dataset(ELEV_PATH)['elevation']
        # interpolate_to_stations(mdf, elev, ELEV_DIR+'elev_interped_obs.zarr')

        # era5 = load_era5()
        # interpolate_to_stations(
        #     mdf,
        #     era5,
        #     STORAGE_DIR+'regridded/era5_t2m_dailymax_interped_obs.zarr',
        #     chunk={'station': -1, 'time': -1},
        # )
        # era5_land = load_era5_land()
        # print("Interpolating ERA5-Land to stations...")
        # interpolate_to_stations(
        #     mdf,
        #     era5_land,
        #     STORAGE_DIR+'regridded/era5_land_t2m_dailymax_interped_obs.zarr',
        #     chunk={'station': -1, 'time': -1},
        # )


        # print("Interpolating CHIRTS to stations...")
        # chirts = load_chirts()
        # interpolate_to_stations(
        #     mdf,
        #     chirts,
        #     STORAGE_DIR+'chirts/interpolated/chirts_tmax_interped_obs.zarr',
        #     chunk={'station': -1, 'time': 30},
        # )
    else:
        print("Skipping interpolation of LST and elevation to stations. Set recompute=True to force recomputation.")



def get_interpolated_data(recompute=False):

    if not recompute and os.path.exists(MGWR_DATA_DIR+'mgwr_climatological_long.parquet'):
        print("Loading climatologically valid data from cache...")
        df = pd.read_parquet(MGWR_DATA_DIR+'mgwr_climatological_long.parquet')
        return df

    tmax_df, stations, az_proj = get_harmonised_data()


    # load the tmax data for the valid stations
    tmax_df = tmax_df.loc[slice(DATE_SLICE.start, DATE_SLICE.stop)]
    tmax_df = tmax_df.reindex(pd.date_range(start=DATE_SLICE.start, end=DATE_SLICE.stop, freq='D'))
    tindex = xr.date_range(start=DATE_SLICE.start, end=DATE_SLICE.stop, freq='D',
                                        calendar='noleap')
    tmax_df = tmax_df[~((tmax_df.index.month == 2) & (tmax_df.index.day == 29))]
    tmax_df.index = tindex
   

    tmax = tmax_df.stack()
    tmax.name = 'tmax'
    tmax = tmax.sort_index()

    lst_day = xr.open_zarr(LST_DIR+'interped/lst_day_interped_obs.zarr')['LST']
    lst_day.name = 'LST_day'
    lst_night = xr.open_zarr(LST_DIR+'interped/lst_night_interped_obs.zarr')['LST']
    lst_night.name = 'LST_night'

    lst_bisq = xr.open_mfdataset(LST_DIR+'interped/lst_day_bisquare_filtered_*px_interped_obs.zarr',
                                 engine='zarr', concat_dim='conv_pixels', combine='nested')['LST']
    lst_bisq.coords['conv_pixels'] = ['LST_day_bisq_10px', 'LST_day_bisq_20px', 'LST_day_bisq_40px', 'LST_day_bisq_80px']
    lst_bisq = lst_bisq.to_dataset(dim='conv_pixels')

    elev = xr.open_zarr(ELEV_DIR+'elev_interped_obs.zarr')['elevation']

    cc = xr.open_zarr(HANSEN_DIR+'interped/cc_interped.zarr')

    ds = xr.merge([lst_day, lst_night, lst_bisq,  
                   elev, cc], 
                   compat='no_conflicts', join='override')
    ds = ds.rename({'station': 'station_id'})
    # select only stations in mdf+tmax
    ds = ds.loc[{'station_id':stations['station_id'].values}]
    # add northing and easting
    ds = ds.assign_coords({'easting': (('station_id'), stations['geometry'].x.values),
                            'northing': (('station_id'), stations['geometry'].y.values)})


    ds = ds.drop_vars(['band', 'spatial_ref'])
    ds = ds.stack(mindex=('time', 'station_id'))
    lst_df = ds.to_dataframe()
    lst_df = lst_df.sort_index()

    df = pd.concat([tmax, lst_df], axis=1)
    # set names for multiindex levels
    df.index.names = ['datetime', 'station_id']
    df = df.reset_index(level='station_id')

    df['year'] = [i.year for i in df.index]
    df['doy'] = [i.dayofyr for i in df.index]

    datetimes = df.reset_index()['datetime'].apply(lambda i: pd.Timestamp(i.strftime()))
    df.index = datetimes

    df.to_parquet(MGWR_DATA_DIR+'mgwr_climatological_long.parquet',
                  index=True, engine='pyarrow')




def get_climatologically_valid_data(climatology_score_threshold=CLIMATOLOGY_SCORE_THRESHOLD,
                                    lst_correlation_threshold=LST_CORRELATION_THRESHOLD,
                                    elevation_threshold=ELEVATION_THRESHOLD):

    tmax_df = get_interpolated_data(recompute=False)
    sdf, mdf, crs = get_harmonised_data(recompute=False)
    mdf = mdf.set_index('station_id')

    station_doy_count = tmax_df.groupby([tmax_df.station_id, tmax_df.doy])['tmax'].count()
    station_doy_mean = station_doy_count.groupby(level='station_id').mean()
    station_doy_std  = station_doy_count.groupby(level='station_id').std()
    score = station_doy_mean / np.sqrt(station_doy_std)
    score = score.sort_values(ascending=False)

    valid_stations = score[score >= climatology_score_threshold].index.get_level_values(0).unique()

    df = tmax_df[tmax_df['station_id'].isin(valid_stations)]


    if lst_correlation_threshold is not None:
        lst_corr = df.groupby('station_id')[['tmax', 'LST_day']].corr().iloc[0::2,-1]
        lst_corr = lst_corr.reset_index(level=1, drop=True)
        valid_stations = lst_corr[lst_corr >= lst_correlation_threshold].index.get_level_values(0).unique()
        df = df[df['station_id'].isin(valid_stations)]

    if elevation_threshold is not None:
        elev = df.groupby('station_id')['elevation'].mean()
        valid_stations = elev[elev < elevation_threshold].index.get_level_values(0).unique()
        df = df[df['station_id'].isin(valid_stations)]

    return df

def interp_cc_to_stations(mdf, recompute=False):
    if not recompute and os.path.exists(HANSEN_DIR+'interped/cc_interped.zarr'):
        print("Loading interpolated canopy cover data from cache...")
        return xr.open_zarr(HANSEN_DIR+'interped/cc_interped.zarr')

    print("Interpolating canopy cover data to stations...")
    cc, cc_loss = _load_canopy_cover_and_loss()
    cc_bisq = xr.open_zarr(HANSEN_DIR+f'cc_bisquare_filtered_20px.zarr')['cc']
    cc_bisq_loss = xr.open_zarr(HANSEN_DIR+f'cc_loss_bisquare_filtered_20px.zarr')['cc_loss']
    ds = xr.Dataset(
        {
            'cc': cc,
            'cc_bisq': cc_bisq,
            'cc_loss': cc_loss,
            'cc_bisq_loss': cc_bisq_loss
        }
    )

    # convert to cftime
    years = cc.year.values
    [cftime.DatetimeNoLeap(year, 7, 2) for year in years]

    ds = ds.assign_coords(year=[cftime.DatetimeNoLeap(year, 7, 2) for year in years])
    ds = ds.rename({'year': 'time'})

    station = xr.DataArray(mdf['station_id'].values, dims='station')
    lat = xr.DataArray(mdf['lat'].values, dims='station', coords={'station': station})
    lon = xr.DataArray(mdf['lon'].values, dims='station', coords={'station': station})
    # interp time to daily noleap
    time = xr.date_range(start=DATE_SLICE.start, end=DATE_SLICE.stop, freq='D', calendar='noleap')


    interped = ds.interp(lat=lat, lon=lon, method='nearest')
    interped = interped.chunk({'station': -1, 'time': -1}).compute()
    interped_time = interped.interp(time=time, method='nearest')
    # fill NaN along the time dimension with nearest neighbour
    interped_time = interped_time.ffill(dim='time').bfill(dim='time')
    interped_time.to_zarr(HANSEN_DIR+'interped/cc_interped.zarr', mode='w')
    return interped_time

#%%
if __name__ == '__main__':
    with local_cluster(n_workers=4, threads_per_worker=6, processes=False, memory_limit='120GB',
                        suppress_dask_warnings=False, dashboard_address=':7891') as cluster:

        print("Loading harmonised data...")
        stations_basin, mdf, crs = get_harmonised_data(recompute=False)
        intepolate_data_to_stations(mdf, recompute=True)
        # interp_cc_to_stations(mdf, recompute=True)
        # get_interpolated_data(recompute=True)

#%% interp_cc_data
