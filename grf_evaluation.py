#%%
from constants import  GRF_RESULTS_DIR, TMAX_RECHUNKED_FILE, STORAGE_DIR, DATE_SLICE, FIGDIR
import pickle as pkl
from tqdm import tqdm
import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import xarray as xr
from ufuncs import get_amazon_basin_mask, local_cluster, get_arc_of_deforestation_mask
from obs_data import get_harmonised_data
import os
import warnings
from glob import glob
import cartopy.crs as ccrs
import contextily as ctx
import cartopy.feature as cf
from obs_data import define_local_azimuthal_projection
# import evaluation metrics
import sklearn
from scipy.stats import linregress
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors

CRS = define_local_azimuthal_projection(recalculate=False)
AMAZON_BASIN = get_amazon_basin_mask(buffer_km=0)['vector']
ARC_OF_DEFORESTATION = get_arc_of_deforestation_mask()
figpath = FIGDIR + 'grf_evaluation/'
os.makedirs(figpath, exist_ok=True)


pretty_model = {'rf': 'Geographical random forest', 'zz': 'Zhang+Zhou',
                'xgb': 'Geographical XGBoost', 'era': 'ERA5', 'era_land': 'ERA5-Land',
                'chirts': 'CHIRTS'}

pretty_model_abbr = {'rf': 'GRF', 'zz': 'ZZ', 'xgb': 'XGB', 'era': 'ERA5', 'era_land': 'ERA5-Land',
                     'chirts': 'CHIRTS'}
_model_colours = {'rf': 'darkorange', 'zz': 'blue', 'era': 'green', 'xgb': 'purple', 'era_land': 'darkgreen',
                  'chirts': 'brown'}
DEFAULT_COMPARISON_MODELS = ('era', 'zz')

# model_type selects the results directory: 'rf' or 'xgb' for current fits.
def as_list(model_type):
    return [model_type] if isinstance(model_type, str) else list(model_type)

def plot_models(model_type, comparison_models=None):
    comparisons = (list(DEFAULT_COMPARISON_MODELS) if comparison_models is None
                   else as_list(comparison_models))
    models = comparisons + as_list(model_type)
    if not models or 'obs' in models or len(models) != len(set(models)):
        raise ValueError('Models must be non-empty, unique, and must not include obs.')
    return models

def model_tag(model_type):
    return '_'.join(as_list(model_type))

def panel_grid(n):
    if n <= 3:
        return (1, n)
    if n == 4:
        return (2, 2)
    if n == 6:
        return (2, 3)
    return ((n + 2) // 3, 3)

def feature_subplots(feature_counts, projection=None):
    if not feature_counts or any(count < 1 for count in feature_counts):
        raise ValueError('Each model must have at least one feature to plot.')
    if len(feature_counts) == 1:
        rows, cols = panel_grid(feature_counts[0])
        rows_per_model = [rows]
    else:
        cols = min(3, max(feature_counts))
        rows_per_model = [(count + cols - 1) // cols for count in feature_counts]
        rows = sum(rows_per_model)
    subplot_kw = {'projection': projection} if projection is not None else {}
    fig, grid = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows),
                             subplot_kw=subplot_kw, squeeze=False)
    axes = []
    start = 0
    for count, model_rows in zip(feature_counts, rows_per_model):
        group = grid[start:start + model_rows].ravel()
        axes.append(group[:count])
        for ax in group[count:]:
            ax.remove()
        start += model_rows
    return fig, axes

def response_features(results):
    features = list(results['features'])
    if 'doy_sin' in features and 'doy_cos' in features:
        features.remove('doy_sin')
        features.remove('doy_cos')
        features.append('doy')
    return features

DENSITY_ALPHA_CUTOFF = 0.1

PRETTY_FEATURES = {'LST_day': 'daytime LST',
                    'LST_night': 'nighttime LST',
                    'LST_day_bisq': 'daytime LST (bisquare filtered)',
                   'elevation': 'Elevation', 
                   'cc': 'Canopy cover',
                   'cc_bisq': 'Canopy cover (bisquare filtered)',
                    'doy': 'seasonal term', 'day': 'trend term'}

def retrieve_pickled_results(sdir, model_type="rf"):

    fpaths = GRF_RESULTS_DIR + f'{model_type}/{sdir}/fold_*_results.pkl'
    fpaths = glob(fpaths)

    dfs = []
    fimps = []
    for fpath in fpaths:
        with open(fpath, 'rb') as f:
            file = pkl.load(f)
            results = file['predictions']
            fimp = file['feature_importances']
            dfs.append(results)
            fimps.append(fimp)

    df = pd.concat(dfs, axis=0)

    fimp = pd.DataFrame(fimps)
    
    return df


#resample to annual
def get_annual_mean_df(df):
    MIN_LEN_THRESH = round(365*.8)
    mean_dfs = []
    for station_id in df.index.get_level_values('station_id').unique():
        # use the second multiindex level to select
        station_df = df.xs(station_id, level='station_id')
        valid = station_df.resample('YS').count().mean(axis=1) > MIN_LEN_THRESH
        mean = station_df.resample('YS').mean()
        mean = mean[valid]
        # append the station_id as outer multiindex level
        mean['station_id'] = station_id
        mean = mean.reset_index().set_index(['station_id', 'datetime'])
        mean_dfs.append(mean)

    mean_df = pd.concat(mean_dfs, axis=0)
    return mean_df



def calc_evaluation_metrics(x, y):
    rmse = sklearn.metrics.root_mean_squared_error(x, y)
    mae = sklearn.metrics.mean_absolute_error(x, y)
    r2 = sklearn.metrics.r2_score(x, y)
    nmb = np.sum(y - x) / np.sum(x)
    return rmse, mae, r2, nmb

def format_evaluation_plot_ax(ax, df):

    maxlim = max([df[sr].dropna().quantile(0.999) for sr in df])
    minlim = min([df[sr].dropna().quantile(0.001) for sr in df])
    ax.set_xlim(minlim, maxlim*1.02)
    ax.set_ylim(minlim, maxlim*1.02)
    
    ax.set_xlabel('Observed Tmax (°C)')
    ax.set_ylabel('Predicted Tmax (°C)')
    
    # ensure axis is square
    ax.set_aspect('equal', adjustable='box')
    ax.grid()
    # make axis background grey
    ax.set_facecolor('lightgrey')

    # add a 1:1 line
    ax.plot([minlim, maxlim*1.02], [minlim, maxlim*1.02], ls='--', lw=1,
            alpha=.7, color='white')





def evaluation_plot(df, x_name, y_name, title, sfname,
                    text_loc=(0.05, 0.95), dpi=150):

    x, y = df[x_name], df[y_name]
    # plot a density scatter plot of tmax_observed vs tmax_predicted
    fig, ax = plt.subplots(figsize=(8, 8))

    if len(x) < 20000:
        ax.plot(x, y, 'o', color='black', markersize=4, alpha=1)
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


    ax.set_title(title)
    fig.savefig(figpath + sfname+'.png', dpi=300, bbox_inches='tight')

def interpolate_zz_to_stations(meta, recompute=False):

    if not recompute and os.path.exists(STORAGE_DIR+'/tmax/obs_interped/tmax_interpolated.zarr'):
        print('Loading precomputed interpolated ZZ data from zarr')
        interpolated_zz = xr.open_zarr(STORAGE_DIR+'/tmax/obs_interped/tmax_interpolated.zarr')['Ta_TMAX']
        return interpolated_zz

    zz = xr.open_zarr(TMAX_RECHUNKED_FILE)['Ta_TMAX']
    lat, lon = meta['lat'].values, meta['lon'].values

    
    with local_cluster(n_workers=6, threads_per_worker=4,
                    memory_limit='100GB', ) as cluster:
        interpolated_zz = zz.interp(lat=xr.DataArray(lat, dims='station_id'), 
                                        lon=xr.DataArray(lon, dims='station_id'))
        interpolated_zz = interpolated_zz.assign_coords(station_id=meta['station_id'].values)
        interpolated_zz = interpolated_zz.chunk({'time':-1})
        print(interpolated_zz.coords)
        interpolated_zz.to_zarr(STORAGE_DIR+'/tmax/obs_interped/tmax_interpolated.zarr', mode='w',
        zarr_format=2)

def merge_interped_into_df(df, interped, name):
    idf = interped.to_pandas()
    idf.index = pd.DatetimeIndex([pd.Timestamp(i.strftime()) for i in  idf.index])
    idf = idf.stack()
    idf.name = name
    idf.index.names = ['datetime', 'station_id']
    # merge into df as a new column, but drop zz where multiindex doesn't overlap
    df = df.merge(idf, how='left', left_index=True, right_index=True)
    return df


def evaluation_plot_with_others(df, title, sfname, alpha, dpi=150,
                                
                                max_elevation=np.inf, model_type='rf',
                                comparison_models=None):


    if max_elevation is not np.inf:
        elev = xr.open_zarr(STORAGE_DIR+'elevation/elev_interped_obs.zarr')['elevation'].compute()
        stations_in = elev[elev <= max_elevation].station.values
        # index by outer row multiindex level
        df = df[df.index.get_level_values('station_id').isin(stations_in)].copy()

    if df['in_arc'].isna().any():
        raise ValueError('Arc membership is missing for one or more observations.')
    in_arc = df.in_arc.astype(bool)
    models = plot_models(model_type, comparison_models)

    # plot a scatter plot of tmax_observed vs tmax_predicted and tmax
    fig, axes = plt.subplots(*panel_grid(len(models)), figsize=(8, 8), dpi=dpi)
    for ax, model in zip(np.ravel(axes), models):


    
        ax.scatter(df['obs'].loc[~in_arc], df[model].loc[~in_arc], alpha=.5, s=10, 
                   color='black', label=f'{pretty_model_abbr[model]} predicted')
        ax.scatter(df['obs'].loc[in_arc], df[model].loc[in_arc], alpha=alpha, s=10,
                     color=_model_colours[model], label=f'{pretty_model_abbr[model]} predicted (arc of deforestation)')

        format_evaluation_plot_ax(ax, df[['obs'] + models])
        ax.set_title(f'{pretty_model[model]}', fontsize=11)

        for label, mask, x, y, colour in (
            ('All', slice(None), 0.22, 0.84, 'black'),
            ('In arc', in_arc, .78, 0.16, _model_colours[model]),
        ):
            subset = df.loc[mask, ['obs', model]].dropna()
            if subset.empty:
                textstr = f'{label}\nNo data'
            else:
                rmse, _, r2, nmb = calc_evaluation_metrics(subset['obs'], subset[model])
                textstr = '\n'.join((
                    label,
                    f'RMSE: {rmse:.2f} °C',
                    f'R²: {r2:.2f}',
                    f'NMB: {nmb:.2%}'
                ))
            ax.text(x, y, textstr, transform=ax.transAxes, fontsize=10,
                    verticalalignment='center', horizontalalignment='center',
                    bbox=dict(boxstyle='round', facecolor='white',
                              alpha=1, edgecolor=colour))

    for ax in np.ravel(axes)[len(models):]:
        ax.remove()

    fig.subplots_adjust(hspace=0.3)


    fig.savefig(figpath + sfname+'.png', dpi=300, bbox_inches='tight')

def plot_eval_metrics_map(df, meta, metric, suptitle,
                          spath_prefix, model_type, comparison_models=None):

    metric_equations = {
        'rmse': lambda x, y: sklearn.metrics.root_mean_squared_error(x, y),
        'mae': lambda x, y: sklearn.metrics.mean_absolute_error(x, y),
        'r2': lambda x, y: sklearn.metrics.r2_score(x, y),
        'nmb': lambda x, y: (np.sum(y - x) / np.sum(x))
    }

    cmap_by_metric = {'rmse':'RdYlGn_r', 
                      'mae':'RdYlGn_r', 
                      'r2':'RdYlGn', 
                      'nmb':'RdBu_r'}

    models = plot_models(model_type, comparison_models)
    gdf = meta.copy().set_index('station_id')
    for model in models:
        met = df.groupby('station_id').apply(lambda x: metric_equations[metric](x['obs'], x[model]))
        gdf = gdf.join(met.rename(f'{metric}_{model}'))

    fig = plt.figure(figsize=(20, 8) if len(models) == 3 else (14, 14))
    axes = [fig.add_subplot(*panel_grid(len(models)), i + 1, projection=CRS) for i in range(len(models))]

    ulim = max(gdf[f'{metric}_{model}'].quantile(.95) for model in models)
    llim = min(gdf[f'{metric}_{model}'].quantile(.05) for model in models)
    if metric == 'nmb': # centre lims around 0 for nmb
        ulim = max(abs(llim), abs(ulim))
        llim = -ulim
    elif metric == 'r2':
        llim = -ulim


    for ax, model in zip(axes, models):
        # add satellite basemap
        ax.set_title(pretty_model[model], fontsize=16)
        ax.set_axis_off()
        ax.add_feature(cf.BORDERS, linewidth=0.5, edgecolor='black')
        ax.add_feature(cf.COASTLINE, linewidth=0.5)
        gdf.plot(ax=ax, column=f'{metric}_{model}', cmap=cmap_by_metric[metric], 
                markersize=50, legend=True, vmin=llim, vmax=ulim,
                edgecolor='white', linewidth=0.5,
                legend_kwds={'label': metric.upper(), 'shrink': 0.7,
                            'orientation': 'horizontal', 'pad': 0.01})
        
        
        AMAZON_BASIN.to_crs(crs=CRS).boundary.plot(ax=ax, color='red', linewidth=1,
                                zorder=10)
        ax.set_extent([AMAZON_BASIN.total_bounds[0]-2, AMAZON_BASIN.total_bounds[2]+2,
                          AMAZON_BASIN.total_bounds[1]-2, AMAZON_BASIN.total_bounds[3]+2], crs=ccrs.PlateCarree())
        ctx.add_basemap(ax, crs=CRS, source=ctx.providers.Esri.WorldImagery,
                                attribution='')

    fig.suptitle(suptitle, fontsize=18, y=.83 if len(models) == 3 else .93)
    fig.savefig(figpath + f'{spath_prefix}_{metric}_evalmap.png', dpi=300, bbox_inches='tight')

def plot_eval_metrics_maps(df, meta, mean_df, model_type, comparison_models=None):
    daily_metrics = ['rmse', 'mae', 'r2', 'nmb']
    annual_metrics = ['rmse', 'mae', 'nmb']
    for metric in daily_metrics:
        plot_eval_metrics_map(df, meta, metric, suptitle=r'Daily T$\mathrm{_{max}}$ evaluation map',
                            spath_prefix='daily', model_type=model_type,
                            comparison_models=comparison_models)
    for metric in annual_metrics:
        plot_eval_metrics_map(mean_df, meta, metric, suptitle=r'Annual mean T$\mathrm{_{max}}$ evaluation map',
                            spath_prefix='annual_mean', model_type=model_type,
                            comparison_models=comparison_models)

def seasonal_evaluation_plot(df, model_type='rf', comparison_models=None):
    df = df.copy()
    # drop all leap days
    df = df[~((df.index.get_level_values('datetime').month == 2) & (df.index.get_level_values('datetime').day == 29))]
    doy_mean = df.groupby(df.index.get_level_values('datetime').dayofyear).mean()

    fig = plt.figure(figsize=(12, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    # plot the observed and predicted tmax as a function of day of year
    ax.plot(doy_mean.index, doy_mean['obs'], label='Observed', color='black', lw=2)
    models = plot_models(model_type, comparison_models)
    for model in models:
        ax.plot(doy_mean.index, doy_mean[model], label=f'{pretty_model_abbr[model]} predicted',
                color=_model_colours[model], lw=2)
    ax.set_xlabel('day of year')
    ax.set_ylabel(r'$\mathrm{T_{max}}$ (°C)')
    ax.legend()

    # Calculate each metric across all daily station values in each season.
    dates = df.index.get_level_values('datetime')
    season = pd.Series(dates.month, index=df.index).map(
        {12: 'DJF', 1: 'DJF', 2: 'DJF', 3: 'MAM', 4: 'MAM', 5: 'MAM',
        6: 'JJA', 7: 'JJA', 8: 'JJA', 9: 'SON', 10: 'SON', 11: 'SON'}
    )
    season_order = ['DJF', 'MAM', 'JJA', 'SON']
    metric_positions = {'RMSE': 0, 'MAE': 1, 'R²': 2, 'NMB': 3}
    seasonal_metrics = {metric: {model: [] for model in models} for metric in metric_positions}

    for season_name in season_order:
        season_df = df.loc[season == season_name]
        for model in models:
            valid = season_df[['obs', model]].dropna()
            metric_values = calc_evaluation_metrics(
                valid['obs'].to_numpy(), valid[model].to_numpy()
            )
            for metric, position in metric_positions.items():
                seasonal_metrics[metric][model].append(metric_values[position])

    for i, (metric, values) in enumerate(seasonal_metrics.items()):
        metric_ax = fig.add_subplot(gs[1 + i // 2, i % 2])
        x = np.arange(len(season_order))
        width = 0.81 / len(models)
        for j, model in enumerate(models):
            metric_ax.bar(x + (j - (len(models) - 1) / 2) * width, values[model], width,
                          label=pretty_model_abbr[model], color=_model_colours[model])
        metric_ax.set_xticks(x, season_order)
        metric_ax.set_title(f'Seasonal {metric}')
        metric_ax.set_ylabel(metric)
        metric_ax.grid(axis='y', alpha=0.3)
        metric_ax.legend()

    fig.tight_layout()
    fig.savefig(figpath + f'{model_tag(model_type)}_seasonal_evaluation.png', dpi=300, bbox_inches='tight')

def trend_evaluation_plot(df, model_type='rf', comparison_models=None):
    df = df.copy()
    tdf = df.reset_index().set_index('datetime')
    tdf = tdf.groupby('station_id').resample('YS').mean().reset_index()
    tdf = tdf.set_index(['datetime'])
    tdf = tdf.drop('station_id', axis=1)
    tdf = tdf.astype(float)

    # calc annual mean across all stations
    annual_mean = tdf.groupby('datetime').mean()

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(annual_mean.index, annual_mean['obs'], label='Observed', color='black', lw=1.5, marker='.')
    models = plot_models(model_type, comparison_models)
    for model in models:
        ax.plot(annual_mean.index, annual_mean[model], label=f'{pretty_model_abbr[model]} predicted',
                color=_model_colours[model], lw=1.5, marker='.')
    ax.set_xlabel('Year')
    ax.set_ylabel(r'$\mathrm{T_{max}}$ (°C)')
    ax.set_title('Annual mean T$_{max}$ trend')
    ax.legend()

    years = np.sort(np.unique(annual_mean.index.year))
    metric_positions = {'RMSE': 0, 'MAE': 1, 'R²': 2, 'NMB': 3}
    annual_metrics = {metric: {model: [] for model in models} for metric in metric_positions}

    for year in years:
        year_df = tdf[tdf.index.year == year]
        for model in models:
            valid = year_df[['obs', model]].dropna()
            metric_values = calc_evaluation_metrics(
                valid['obs'].to_numpy(), valid[model].to_numpy()
            )
            for metric, position in metric_positions.items():
                annual_metrics[metric][model].append(metric_values[position])

    for i, (metric, values) in enumerate(annual_metrics.items()):
        metric_ax = fig.add_subplot(gs[1 + i // 2, i % 2])
        for model in models:
            metric_ax.plot(years, values[model], label=pretty_model_abbr[model],
                           color=_model_colours[model], marker='o', lw=1.5)
        metric_ax.set_title(f'Annual {metric}')
        metric_ax.set_ylabel(metric)
        metric_ax.grid(axis='y', alpha=0.3)
        if i in (2, 3):
            metric_ax.set_xlabel('Year')
        metric_ax.tick_params(axis='x', rotation=45)
        metric_ax.legend()

    fig.tight_layout()
    fig.savefig(figpath + f'{model_tag(model_type)}_annual_trend_evaluation.png', dpi=300, bbox_inches='tight')


def retrieve_final_model_results(sdir, model_type="rf"):
    spath = os.path.join(GRF_RESULTS_DIR, f'{model_type}/{sdir}/grf_final_model.pkl')
    with open(spath, 'rb') as f:
        results = pkl.load(f)
    return results

def plot_feature_importance(results):

    mod = results['model']
    features = results['features']

    feature_importances = pd.DataFrame(columns=features)
    for i, local_model in enumerate(mod.local_models):
        station_id = mod.station_ids[i]
        fimp = local_model.feature_importances_
        x, y = mod.station_coords[i]
        feature_importances.loc[station_id] = list(fimp)

    if 'doy_sin' in feature_importances.columns and 'doy_cos' in feature_importances.columns:
        feature_importances['doy'] = feature_importances['doy_sin'] + feature_importances['doy_cos']
        feature_importances = feature_importances.drop(columns=['doy_sin', 'doy_cos'])

    fig, ax = plt.subplots(figsize=(10, 6))
    feature_importances.mean().plot(kind='bar', ax=ax)
    # add std as error bars
    ax.errorbar(x=np.arange(len(feature_importances.columns)),
                y=feature_importances.mean(),
                 yerr=feature_importances.std(),
                 fmt='none', ecolor='black', capsize=5)
    # pretty labels
    ax.set_xticklabels([PRETTY_FEATURES.get(col, col) for col in feature_importances.columns], 
                       rotation=0)
    ax.set_ylabel('realtive feature importance')
    ax.grid(axis='y', alpha=0.3)



def plot_feature_importance_maps(results, model_type='rf'):
    # results is a list with one final-model result per tree model in model_type
    model_types = as_list(model_type)
    gdfs = []
    for res in results:
        mod = res['model']
        features = res['features']

        feature_importances = pd.DataFrame(columns=features + ['x', 'y'])
        for i, local_model in enumerate(mod.local_models):
            station_id = mod.station_ids[i]
            fimp = local_model.feature_importances_
            x, y = mod.station_coords[i]
            feature_importances.loc[station_id] = list(fimp) + [x, y]

        gdf = gpd.GeoDataFrame(feature_importances, geometry=gpd.points_from_xy(feature_importances['x'], feature_importances['y']), crs=CRS)
        # sum doy_sin and doy_cos to get a single feature importance for day of year
        if 'doy_sin' in gdf and 'doy_cos' in gdf:
            gdf['doy'] = gdf['doy_sin'] + gdf['doy_cos']
            gdf = gdf.drop(columns=['doy_sin', 'doy_cos'])
        gdf = gdf.drop(columns=['x', 'y'])
        gdfs.append(gdf)
    west, south, east, north = AMAZON_BASIN.to_crs(epsg=4326).total_bounds

    fig, axes = feature_subplots(
        [len(gdf.columns.drop('geometry')) for gdf in gdfs], projection=CRS
    )
    for tree_model, gdf, model_axes in zip(model_types, gdfs, axes):
        prefix = f'{pretty_model_abbr[tree_model]} ' if len(gdfs) > 1 else ''
        for ax, feature in zip(model_axes, gdf.columns.drop('geometry')):
            gdf.plot(ax=ax, column=feature, cmap='viridis', markersize=50, legend=True,
                    legend_kwds={'label': f'{feature} feature importance', 'shrink': 0.7,
                                'orientation': 'horizontal', 'pad': 0.01},
                    edgecolor='white', linewidth=0.5)
            AMAZON_BASIN.to_crs(crs=CRS).boundary.plot(ax=ax, color='red', linewidth=1,
                                    zorder=10)
            ax.set_title(f'{prefix}{PRETTY_FEATURES.get(feature, feature)} feature importance')
            ax.set_axis_off()
            
            
            ax.set_extent([west - 2, east + 2, south - 2, north + 2], crs=ccrs.PlateCarree())
            ctx.add_basemap(ax, crs=CRS, source=ctx.providers.Esri.WorldImagery,
                                        attribution='')
    fig.tight_layout()
    fig.savefig(figpath + f'{model_tag(model_type)}_feature_importance.png', dpi=300, bbox_inches='tight')

#%%
# Segments with relative density (0-1) below this are fully transparent.
DENSITY_ALPHA_CUTOFF = 0.05


def plot_feature_response(sdir, final_model_results, model_type="rf", station_arc=None):
    """Plot centered station ALE curves and equal-station means without extrapolation."""
    if final_model_results.get('feature_response_type') != 'ale':
        raise ValueError('Saved feature responses are not ALE; refit the final model to calculate ALE.')

    global figpath
    figpath = os.path.join(FIGDIR, 'grf_evaluation', model_type, sdir) + '/'
    os.makedirs(figpath, exist_ok=True)

    if station_arc is None:
        _, meta, _ = get_harmonised_data()
        station_arc = station_arc_membership(meta)
    if not station_arc.index.is_unique:
        raise ValueError('Arc membership must have a unique entry for each station.')

    feature_responses = final_model_results['feature_responses']
    features = response_features(final_model_results)


    fig, axes = feature_subplots([len(features)])

    for ax, feature in zip(axes[0], features):

        fdf = feature_responses[feature]
        stations = fdf.station_id.unique()
        arc_membership = station_arc.reindex(stations)
        if arc_membership.isna().any():
            missing = arc_membership.index[arc_membership.isna()].tolist()
            raise ValueError(f'Arc membership is missing for stations: {missing}')
        in_arc = arc_membership.to_numpy(dtype=bool)

        curves, densities = [], []
        for station_id in stations:
            station_fdf = fdf.loc[fdf['station_id'] == station_id].sort_index()
            curves.append(station_fdf['eff'])
            # the first edge has no bin width, so borrow the next bin's density
            densities.append(station_fdf['density'].bfill())

        visible_points = []
        all_density = fdf['density'].bfill()
        d_min, d_max = all_density.min(), all_density.max()
        for curve, density in zip(curves, densities):
            alpha = ((density - d_min) / (d_max - d_min)).fillna(0).to_numpy()
            points = np.column_stack([curve.index.to_numpy(dtype=float), curve.to_numpy()])
            segments = np.stack([points[:-1], points[1:]], axis=1)
            lc = LineCollection(segments, colors='grey', linewidths=1)
            segment_alpha = (alpha[:-1] + alpha[1:]) / 2
            segment_alpha = np.where(segment_alpha < DENSITY_ALPHA_CUTOFF, 0, segment_alpha)
            lc.set_alpha(segment_alpha)
            visible_points.append(segments[segment_alpha > 0].reshape(-1, 2))
            ax.add_collection(lc)

        for label, selected, colour in (
            ('All stations', np.ones(len(stations), dtype=bool), 'firebrick'),
            ('In arc', in_arc, 'darkorange'),
        ):
            chosen = np.flatnonzero(selected)
            x = np.unique(np.concatenate([curves[i].index.to_numpy(dtype=float) for i in chosen]))

            def on_grid(series):
                return np.array([np.interp(x, series[i].index.to_numpy(dtype=float),
                                           series[i].to_numpy(), left=np.nan, right=np.nan)
                                 for i in chosen])

            mean_y = np.nanmean(on_grid(curves), axis=0)
            mean_density = np.nanmean(on_grid(densities), axis=0)

            # Alpha is proportional to the mean data density along the curve.
            point_alpha = np.nan_to_num(mean_density / np.nanmax(mean_density))
            segment_alpha = (point_alpha[:-1] + point_alpha[1:]) / 2
            segment_alpha = np.where(segment_alpha < DENSITY_ALPHA_CUTOFF, 0, segment_alpha)

            points = np.column_stack([x, mean_y])
            segments = np.stack([points[:-1], points[1:]], axis=1)
            rgba = np.tile(mcolors.to_rgba(colour), (len(segments), 1))
            rgba[:, 3] = segment_alpha
            visible_points.append(segments[segment_alpha > 0].reshape(-1, 2))
            ax.add_collection(LineCollection(segments, colors=rgba, linewidths=3))
            ax.plot([], [], color=colour, lw=3, label=label)

        # limit the axes to the parts of the curves that are actually visible
        visible = np.concatenate(visible_points)
        visible = visible[np.isfinite(visible).all(axis=1)]
        if len(visible):
            lo, hi = visible.min(axis=0), visible.max(axis=0)
            pad = 0.05 * np.where(hi > lo, hi - lo, 1)
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
            ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
        

        ax.set_title(f'{PRETTY_FEATURES.get(feature, feature)}')
        ax.set_xlabel(f'{PRETTY_FEATURES.get(feature, feature)}')
        ax.set_ylabel('Centered ALE effect on Tmax (°C)')
        ax.grid(alpha=0.3)
        ax.margins(x=0, y=0)
         

    fig.subplots_adjust(hspace=0.3)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(labels), frameon=False,
               bbox_to_anchor=(0.5, 0.05))

    fig.savefig(figpath + f'{model_type}_feature_response.png', dpi=300, bbox_inches='tight')

plot_feature_response(sdir=sdir, final_model_results=res, model_type=m,
                              station_arc=station_arc)
#%%
def elev_bands_evalution(df, sname, model_type='rf', comparison_models=None):

    elev = xr.open_zarr(STORAGE_DIR+'elevation/elev_interped_obs.zarr')['elevation'].compute()
    # get elevation percentile bounds
    elev_bounds = elev.quantile(np.arange(0, 1.1, 0.1)).values
    bound_stations = [elev.loc[(elev >= elev_bounds[i]) & (elev < elev_bounds[i+1])].station.values for i in range(len(elev_bounds)-1)]



    def _elev_bands_evalution(df):
        # make range index
        met_res = pd.DataFrame(columns=['rmse', 'mae', 'r2', 'nmb'])
        for stations in bound_stations:
            
            df_band = df.loc[df.index.get_level_values('station_id').isin(stations)]
            elev_median = elev.loc[{'station':stations}].median().item()
            rmse, mae, r2, nmb = calc_evaluation_metrics(df_band['obs'], df_band[model])

            met_res.loc[elev_median] = [rmse, mae, r2, nmb]
        return met_res

    pdf = {}
    models = plot_models(model_type, comparison_models)
    for model in models:
        pdf[model] = _elev_bands_evalution(df)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i, metric in enumerate(['rmse', 'mae', 'r2', 'nmb']):
        ax = axes.flatten()[i]
        for model in models:
            x, y = pdf[model].index, pdf[model][metric]
            ax.plot(x, y, label=pretty_model[model], marker='o', lw=2,
                    ls='', color=_model_colours[model])
        # plot line between pairs of model points for each elevation decile
        if 'zz' in models:
            for tree_model in as_list(model_type):
                for j in range(len(pdf[tree_model])):
                    ax.plot([pdf[tree_model].index[j], pdf['zz'].index[j]],
                            [pdf[tree_model][metric].iloc[j], pdf['zz'][metric].iloc[j]],
                            color='grey', alpha=0.5, lw=1)
        ax.set_title(f'{metric.upper()} by elevation decile')
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_xlabel('Median elevation of decile (m)')
        ax.set_ylabel(metric.upper())
        # make x scale log
        ax.set_xscale('log')
    fig.subplots_adjust(hspace=0.3)
    fig.savefig(figpath + f'{model_tag(model_type)}_elev_bands_evaluation_{sname}.png', dpi=300, bbox_inches='tight')



def percentile_evaluation_plot(df, model_type='rf', comparison_models=None):
    # bin obs into percentiles and calculate metrics for each percentile bin
    percentiles = np.arange(0, 101, 10)
    obs_percentiles = np.percentile(df['obs'], percentiles)
    obs_bin = pd.cut(df['obs'], bins=obs_percentiles, labels=percentiles[1:], include_lowest=True)
    # median observed value for each percentile bin (shared by all models)
    obs_median = df['obs'].groupby(obs_bin, observed=True).median()

    models = plot_models(model_type, comparison_models)
    metric_names = ['rmse', 'mae', 'nmb']
    metrics = {model: pd.DataFrame(columns=metric_names) for model in models}
    for model in models:
        for p in percentiles[1:]:
            df_p = df[obs_bin == p]
            rmse, mae, _, nmb = calc_evaluation_metrics(df_p['obs'], df_p[model])
            metrics[model].loc[p] = [rmse, mae, nmb]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    for ax, metric in zip(axes, metric_names):
        for model in models:
            ax.plot(obs_median.values, metrics[model][metric], marker='o', lw=2,
                    color=_model_colours[model], label=pretty_model_abbr[model])
        ax.set_title(f'{metric.upper()} by observed percentile')
        ax.grid(alpha=0.3)
        ax.set_xlabel('Median observed value of percentile bin (°C)')
        ax.set_ylabel(metric.upper())
        ax.legend()
    fig.subplots_adjust(hspace=0.4)
    fig.savefig(figpath + f'{model_tag(model_type)}_percentile_evaluation.png', dpi=300, bbox_inches='tight')

def plot_lapse_rate_regression(baseline):
    fig, ax = plt.subplots(figsize=(6, 4.5))

    baseline['station_means'].plot.scatter(x='elevation', y='tmax',
                                        ax=ax, alpha=0.5, color='black')
    intercept = baseline['intercept']
    slope = baseline['slope_per_km']
    # plot regression line
    x = np.array([baseline['station_means']['elevation'].min(), baseline['station_means']['elevation'].max()])
    y = intercept + slope * x / 1000
    ax.plot(x, y, color='orange', lw=2, label=f'lapse rate: {slope:.2f} °C/km')
    ax.set_ylabel('Station mean T$_{max}$ (°C)')
    ax.set_xlabel('Elevation (m)')
    ax.legend()
    ax.grid(alpha=0.3, ls='--')
    fig.savefig(figpath + 'lapse_rate_regression.png', 
                dpi=300, bbox_inches='tight')

def plot_feature_slope_maps(results, model_type='rf'):
    """Map station-wise linear ALE slopes, including the joint DOY response."""
    model_types = as_list(model_type)
    if len(results) != len(model_types):
        raise ValueError('Provide one final-model result per model type.')
    if any(res.get('feature_response_type') != 'ale' for res in results):
        raise ValueError('Saved feature responses are not ALE; refit the final model to calculate ALE.')

    features_by_model = [response_features(res) for res in results]
    fig, axes = feature_subplots([len(features) for features in features_by_model],
                                 projection=CRS)
    west, south, east, north = AMAZON_BASIN.to_crs(epsg=4326).total_bounds
    for tree_model, res, features, model_axes in zip(model_types, results, features_by_model, axes):
        model = res['model']
        station_ids = pd.Index(model.station_ids, name='station_id')
        if not station_ids.is_unique or len(station_ids) != len(model.station_coords):
            raise ValueError('Model station IDs must be unique and match station coordinates.')
        coords = np.asarray(model.station_coords)
        locations = gpd.GeoDataFrame(
            index=station_ids, geometry=gpd.points_from_xy(coords[:, 0], coords[:, 1]), crs=CRS
        )
        prefix = f'{pretty_model_abbr[tree_model]} ' if len(results) > 1 else ''
        for ax, feature in zip(model_axes, features):
            response = res['feature_responses'][feature]
            unknown_stations = pd.Index(response['station_id'].unique()).difference(station_ids)
            if len(unknown_stations):
                raise ValueError(f'Feature {feature} has unknown station IDs: {unknown_stations.tolist()}')
            slopes = {}
            for station_id, group in response.groupby('station_id'):
                x = np.asarray(group.index, dtype=float)
                y = group['eff'].to_numpy(dtype=float)
                valid = np.isfinite(x) & np.isfinite(y)
                if valid.sum() < 2 or np.unique(x[valid]).size < 2:
                    slopes[station_id] = np.nan
                else:
                    slopes[station_id] = linregress(x[valid], y[valid]).slope
            gdf = locations.join(pd.Series(slopes, name='slope'))
            missing = gdf['slope'].isna().sum()
            if missing:
                warnings.warn(f'{tree_model} {feature}: slope undefined for {missing} stations.',
                              stacklevel=2)
            if gdf['slope'].notna().any():
                limit = gdf['slope'].abs().max()
                if limit == 0:
                    limit = 1
                label = '°C/day' if feature in ('doy', 'day') else f'°C / {PRETTY_FEATURES.get(feature, feature)}'
                gdf.plot(ax=ax, column='slope', cmap='coolwarm', markersize=50, legend=True,
                         vmin=-limit, vmax=limit, edgecolor='white', linewidth=0.5,
                         legend_kwds={'label': label, 'shrink': 0.7,
                                      'orientation': 'horizontal', 'pad': 0.01})
            else:
                ax.text(0.5, 0.5, 'No valid slopes', transform=ax.transAxes, ha='center')
            AMAZON_BASIN.to_crs(crs=CRS).boundary.plot(ax=ax, color='red', linewidth=1, zorder=10)
            ax.set_extent([west - 2, east + 2, south - 2, north + 2], crs=ccrs.PlateCarree())
            ax.set_title(f'{prefix}{PRETTY_FEATURES.get(feature, feature)} ALE slope')
            ax.set_axis_off()
            ctx.add_basemap(ax, crs=CRS, source=ctx.providers.Esri.WorldImagery, attribution='')
    fig.tight_layout()
    fig.savefig(figpath + f'{model_tag(model_type)}_feature_slope_maps.png', dpi=300, bbox_inches='tight')

def station_arc_membership(meta, mask=ARC_OF_DEFORESTATION):
    """Return arc membership indexed by station ID."""
    gdf = meta.copy()
    # convert mask (dataarray)
    mask_px = mask.stack(points=('lat', 'lon')).to_dataframe(name='in_arc').reset_index().dropna()
    mask_gdf = gpd.GeoDataFrame(mask_px, geometry=gpd.points_from_xy(mask_px['lon'], mask_px['lat']), crs=mask.rio.crs)
    # buffer all points by 1 degree
    mask_gdf['geometry'] = mask_gdf.geometry.buffer(1.0)
    # dissolve all buffered polygons into a single polygon
    mask_poly = mask_gdf.dissolve().geometry
    mask_poly = mask_poly.set_crs(ccrs.PlateCarree())
    mask_poly = mask_poly.to_crs(gdf.crs)

    if 'station_id' in gdf.columns:
        gdf = gdf.set_index('station_id')
    elif gdf.index.name != 'station_id':
        raise ValueError('Station metadata must contain station IDs.')
    return gdf.geometry.intersects(mask_poly.iloc[0]).rename('in_arc')

def tag_station_arc_defor(df, meta, mask=ARC_OF_DEFORESTATION, station_arc=None):
    """Add a boolean column to indicate whether each station is within the ARC deforestation mask."""

    if station_arc is None:
        station_arc = station_arc_membership(meta, mask)

    # tag df with in_arc based on station_id
    df = df.copy()
    df = df.reset_index().set_index('station_id')
    df['in_arc'] = df.index.map(station_arc)
    df = df.reset_index().set_index(['station_id', 'datetime'])
    return df

def evaluate_grf(sdir, model_type="rf", comparison_models=None):
    """Evaluate saved cross-validation and final-model results.

    Select the same ``sdir`` and ``model_type`` used by ``fit_evaluate_grf``.
    Fold predictions include the fitted linear lapse-rate baseline.
    Feature-response plots show centered ALE effects, not absolute temperatures.
    Final-model results saved before ALE was added must be refitted for these plots.
    ``comparison_models`` selects optional datasets (era, zz, era_land);
    None uses era and zz, and an empty list compares only the fitted models.
    Observations are always included. Add new datasets to comparison_loaders
    and the model label and colour dictionaries.
    Basin membership is saved as ``in_basin`` in predictions and station metadata.
    """

    global figpath
    figpath = os.path.join(FIGDIR, 'grf_evaluation', model_tag(model_type), sdir) + '/'
    os.makedirs(figpath, exist_ok=True)
    tree_models = as_list(model_type)
    if not tree_models:
        raise ValueError('At least one fitted model must be selected.')
    models = plot_models(model_type, comparison_models)
    comparison_models = models[:len(models) - len(tree_models)]
    comparison_loaders = {
        'zz': lambda meta: interpolate_zz_to_stations(meta, recompute=False) / 10,
        'era': lambda meta: xr.open_zarr(
            STORAGE_DIR+'regridded/era5_t2m_dailymax_interped_obs.zarr')['t2m'] - 273.15,
        'era_land': lambda meta: xr.open_zarr(
            STORAGE_DIR+'regridded/era5_land_t2m_dailymax_interped_obs.zarr')['t2m'] - 273.15,
        'chirts': lambda meta: xr.open_zarr(
            STORAGE_DIR+'chirts/interpolated/chirts_tmax_interped_obs.zarr')['tmax'],
    
    }
    unknown = set(comparison_models) - comparison_loaders.keys()
    if unknown:
        raise ValueError(f'Unsupported comparison models: {sorted(unknown)}')
    dfs = [retrieve_pickled_results(sdir=sdir, model_type=m).rename({'pred': m}, axis=1) for m in tree_models]
    df = pd.concat([dfs[0]] + [d[[m]] for d, m in zip(dfs[1:], tree_models[1:])], axis=1)
    in_basin = df.groupby(level='station_id')['in_basin'].first() if 'in_basin' in df else None
    df = df[['obs'] + tree_models]
    all_obs, meta, _ = get_harmonised_data()
    if in_basin is not None:
        meta = meta.copy()
        meta['in_basin'] = meta['station_id'].map(in_basin)
    
    for model in comparison_models:
        df = merge_interped_into_df(df, comparison_loaders[model](meta), model)
    
    station_arc = station_arc_membership(meta)
    df = tag_station_arc_defor(df, meta, station_arc=station_arc)
    
    df = df.dropna(subset=['obs'] + models)
    mean_df = get_annual_mean_df(df)
    station_mean_df = df.groupby(level='station_id').mean()

    evaluation_plot_with_others(df, title='Daily T$_{max}$ evaluation', sfname=f'{model_tag(model_type)}_daily_evaluation',
                                alpha=0.1, model_type=model_type, comparison_models=comparison_models,
                                max_elevation=2000)
    evaluation_plot_with_others(mean_df, title='Annual mean T$_{max}$ evaluation', sfname=f'{model_tag(model_type)}_annual_mean_evaluation',
                                alpha=0.5, model_type=model_type, comparison_models=comparison_models,
                                max_elevation=2000)
    evaluation_plot_with_others(station_mean_df, title='Station mean T$_{max}$ evaluation', sfname=f'{model_tag(model_type)}_station_mean_evaluation',
                                max_elevation=2000,
                                alpha=0.8, model_type=model_type, comparison_models=comparison_models)
    
    plot_eval_metrics_maps(df, meta, mean_df, model_type, comparison_models)
    seasonal_evaluation_plot(df, model_type=model_type, comparison_models=comparison_models)
    trend_evaluation_plot(df, model_type=model_type, comparison_models=comparison_models)
    elev_bands_evalution(df, sname='daily', model_type=model_type, comparison_models=comparison_models)
    elev_bands_evalution(mean_df, sname='annual', model_type=model_type, comparison_models=comparison_models)
    elev_bands_evalution(station_mean_df, sname='station_mean', model_type=model_type,
                        comparison_models=comparison_models)
    percentile_evaluation_plot(df, model_type=model_type, comparison_models=comparison_models)


    final_model_results = [retrieve_final_model_results(sdir=sdir, model_type=m) for m in tree_models]
    plot_feature_importance(final_model_results[0])
    plot_feature_importance_maps(final_model_results, model_type=model_type)
    plot_feature_slope_maps(final_model_results, model_type=model_type)
    # plot_feature_response resets figpath to the single-model directory
    for m, res in zip(tree_models, final_model_results):
        plot_feature_response(sdir=sdir, final_model_results=res, model_type=m,
                              station_arc=station_arc)
    plot_lapse_rate_regression(final_model_results[0]['baseline'])

#%% 
if __name__ == "__main__":
    evaluate_grf(sdir='lst_bisq', model_type='rf',
                 comparison_models=['zz', 'chirts', 'era'])

#%%
sdir = 'lst_bisq'
model_type = 'rf'
comparison_models = ['zz', 'chirts', 'era']