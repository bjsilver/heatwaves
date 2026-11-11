#%%
import os
import re
from glob import glob
import cartopy.crs as ccrs
from matplotlib import cm
import matplotlib.pyplot as plt
from meteostat import daily
import numpy as np
import pandas as pd
import pyarrow
import contextily as ctx
from constants import FIGDIR, STORAGE_DIR, IND_VAR_BINS, RESULTS_BBOX, MWA_DIR, ZZ_ORIGINAL_RES
import dask.dataframe as dd
from dask import delayed
from dask.diagnostics import ProgressBar
from functools import lru_cache
import os
import xyzservices.providers as xyz

MWA_FIGDIR = FIGDIR + 'mwa_results/'

COARSEN_FACTORS = [None, 2, 4, 8, 16, 32]

CARTO_POSITRON  = xyz.CartoDB.Positron.copy()
CARTO_POSITRON["url"] += f"?key={os.environ['CARTO_API_KEY']}"

IND_DIFF_THRESH = 10

top_bins = {'cc': '90-100'}

tmax_str = r'$\mathrm{T_{max}}$'
pretty = {
    'heatwaves_gapfilled': 'gap-filled heatwaves',
    'heatwaves': 'heatwaves',
    'cc': 'canopy cover',
    'tmax': f'{tmax_str}',
    'tmax_era5': f'{tmax_str} (ERA5)',
    'absthresh_heatwaves': 'absolute threshold heatwaves',
    'warmest_days': 'temperature of warmest days',
    'lst': 'LST',
    'tmax_grf': f'{tmax_str} (GRF)',
    'tmax_grf_gam_noelev': f'{tmax_str} (GAM+GRF)',
    'tmax_grf_gam': f'{tmax_str} (GAM+GRF)',
    'heatwaves_grf_gapfilled': 'gap-filled heatwaves (GRF)',
}

units = {
    'heatwaves_gapfilled': 'days/year',
    'heatwaves': 'days/year',
    'cc': '%',
    'tmax': '°C',
    'tmax_era5': '°C',
    'absthresh_heatwaves': 'days/year',
    'warmest_days': '°C',
    'lst': '°C',
    'tmax_grf': '°C',
    'tmax_grf_gam_noelev': '°C',
    'tmax_grf_gam': '°C',
    'heatwaves_grf_gapfilled': 'days/year',
}


def build_stats_sname(dep_var_name, ind_var_name, aggregation, coarsen_factor=None):
    if ind_var_name not in {'cc', 'cc_era5'}:
        raise ValueError(f'Unsupported independent variable: {ind_var_name}')

    aggregation_part = f'_{aggregation}' if aggregation is not None else ''
    coarsen_part = f'_coarsened{coarsen_factor}' if coarsen_factor is not None else ''

    return (
        f'{dep_var_name}{aggregation_part}_vs_{ind_var_name}'
        f'{coarsen_part}_mwa_members_parquet'
    )


def _join_member_partition(ind_path, dep_path, join_keys, ind_cols, dep_cols, output_cols, derive_year_from_time=False):
    ind_df = pd.read_parquet(ind_path, columns=ind_cols)
    dep_df = pd.read_parquet(dep_path, columns=dep_cols)

    if derive_year_from_time:
        dep_df['year'] = pd.to_datetime(dep_df['time']).dt.year.astype(str)

    merged = dep_df.merge(ind_df, how='inner', on=join_keys, sort=False)
    return merged.loc[:, output_cols]


def load_mwa_results_file_paired(sname, ind_var_name, aggregation):

    if aggregation == 'daily':
        raise ValueError('daily aggregation not yet supported')

    if not hasattr(pyarrow, 'lib'):
        raise RuntimeError(
            'PyArrow did not initialize correctly; restart the kernel and verify '
            'the PyArrow installation before reading MWA parquet members.'
        )
    
    version_dirs = sorted(glob(os.path.join(MWA_DIR, sname, 'version=*')))
    if not version_dirs:
        raise FileNotFoundError(f'No version directories found for {sname}')

    if aggregation == 'daily':
        time_dim = 'time'
        join_keys = ['year', 'lat', 'lon']
        output_cols = [
            'time', 'year', 'lat', 'lon',
            'dep_centre', 'dep_neighbour', 'ind_centre', 'ind_neighbour',
            'ind_neighbour_mean',  'dep_neighbour_mean',
        ]
        ind_cols = ['lat', 'lon', 'year', 'ind_centre', 'ind_neighbour', 'ind_neighbour_mean',
                    ]
        dep_cols = ['lat', 'lon', 'time', 'dep_centre', 'dep_neighbour',
                    'dep_neighbour_mean']
        derive_year_from_time = True
    else:
        time_dim = 'year'
        join_keys = ['year', 'lat', 'lon']
        output_cols = [
            'year', 'lat', 'lon', 'dep_centre', 'dep_neighbour', 'ind_centre', 'ind_neighbour',
            'ind_neighbour_mean',  'dep_neighbour_mean',
        ]
        ind_cols = ['lat', 'lon', 'year', 'ind_centre', 'ind_neighbour', 'ind_neighbour_mean',
                    ]
        dep_cols = ['lat', 'lon', 'year', 'dep_centre', 'dep_neighbour',
                    'dep_neighbour_mean']
        derive_year_from_time = False

    delayed_parts = []
    for version_dir in version_dirs:
        ind_dir = os.path.join(version_dir, 'ind')
        dep_dir = os.path.join(version_dir, 'dep')
        ind_files = {os.path.basename(path) for path in glob(os.path.join(ind_dir, '*.parquet'))}
        dep_files = {os.path.basename(path) for path in glob(os.path.join(dep_dir, '*.parquet'))}

        common_files = sorted(ind_files.intersection(dep_files))
        for fname in common_files:
            delayed_parts.append(
                delayed(_join_member_partition)(
                    os.path.join(ind_dir, fname),
                    os.path.join(dep_dir, fname),
                    join_keys,
                    ind_cols,
                    dep_cols,
                    output_cols,
                    derive_year_from_time,
                )
            )

    if not delayed_parts:
        raise FileNotFoundError(
            f'No common parquet filenames found between ind/dep partitions for {sname}'
        )

    meta_dict = {
        time_dim: 'str',
        'lat': 'float64',
        'lon': 'float64',
        'dep_centre': 'float32',
        'dep_neighbour': 'float32',
        'ind_centre': 'float32',
        'ind_neighbour': 'float32',
        'ind_neighbour_mean': 'float32',
        'dep_neighbour_mean': 'float32',
    }
    if aggregation == 'daily':
        meta_dict['year'] = 'str'

    meta = pd.DataFrame({col: pd.Series(dtype=dtype) for col, dtype in meta_dict.items()})
    ddf = dd.from_delayed(delayed_parts, meta=meta)
    breakpoint()
    with ProgressBar():
        df = ddf.compute(num_workers=64, memory_limit='2GB')
    df = df.dropna(how='any')
    df = df.set_index([time_dim, 'lat', 'lon'])

    if ind_var_name != 'cc':
        raise ValueError("MWA plotting supports only ind_var_name='cc'.")

    df['ind_diff'] = df['ind_neighbour'] - df['ind_centre']
    df['dep_diff'] = df['dep_centre'] - df['dep_neighbour']

    # drop row if less than ind_diff threshold
    df = df[df['ind_diff'] >= IND_DIFF_THRESH]

    return df

# @lru_cache(maxsize=128)
def load_and_cache_all_coarsens(dep_var_name, ind_var_name, aggregation,
                reset_caches=None, years=None, coarsen_factors=COARSEN_FACTORS):
    """compute all dfs for all coarsen factors and cache them to parquet
       if the cache already exists then load from cache instead of recomputing"""

    time_dim = 'year' if aggregation != 'daily' else 'time'
    cache_root = os.path.join(MWA_DIR, 'paired_cache')
    os.makedirs(cache_root, exist_ok=True)

    coarsen_dfs = {}

    for coarsen_factor in coarsen_factors:
        sname = build_stats_sname(dep_var_name, ind_var_name, aggregation, coarsen_factor)
        cache_dir = os.path.join(cache_root, sname)
        cache_file = os.path.join(cache_dir, 'data.parquet')

        if reset_caches and os.path.isfile(cache_file):
            print(f'Removing cached paired dataframe for {sname} at {cache_file}')
            os.remove(cache_file)

        if os.path.isfile(cache_file):
            print(f'Loading cached paired dataframe for {sname} from {cache_file}')
            df = pd.read_parquet(cache_file)

        else:
            print(f'Computing paired dataframe for {sname} and caching to {cache_file}')
            df = load_mwa_results_file_paired(sname=sname, ind_var_name=ind_var_name,
                                               aggregation=aggregation)
            os.makedirs(cache_dir, exist_ok=True)
            df.reset_index().to_parquet(cache_file, engine='pyarrow', index=False)
        

        if isinstance(df.index, pd.MultiIndex):
            df = df.reset_index()
        coarsen_dfs[coarsen_factor] = df


    if years is not None:
        for coarsen_factor in coarsen_dfs:
            df = coarsen_dfs[coarsen_factor].astype(float)
            df = df[df[time_dim].isin(years)]
            coarsen_dfs[coarsen_factor] = df
    return coarsen_dfs



def bin_df(dfs):
    bdfs = {}
    for coarsen_factor in COARSEN_FACTORS:
        df = dfs[coarsen_factor].set_index(['year', 'lat', 'lon']).sort_index()
        # calculate the mean dep_value for each bin of ind_diff
        # Use the IND_VAR_BINS to define the bins
        binsr = pd.cut(df['ind_diff'], IND_VAR_BINS['cc_loss'])
        binned = df.groupby(binsr)['dep_diff'].agg(['mean', 'count', 'std']).reset_index()
        bdfs[coarsen_factor] = binned
    return bdfs


def resolve_member_dirs(
    dep_var_name,
    ind_var_name,
    aggregation,
    coarsen_factor=None,
    reset_caches=None,
):
    # Compatibility shim: keep old call sites working with the new cached paired data.
    sname = build_stats_sname(dep_var_name, ind_var_name, aggregation, coarsen_factor)
    coarsen_dfs = load_and_cache_all_coarsens(
        dep_var_name=dep_var_name,
        ind_var_name=ind_var_name,
        aggregation=aggregation,
        reset_caches=reset_caches,
    )
    if coarsen_factor not in coarsen_dfs:
        raise KeyError(f'Coarsen factor {coarsen_factor} not available for {sname}')
    return sname, coarsen_dfs[coarsen_factor]


@lru_cache(maxsize=128)
def member_dir_to_df(member_source, years=None, area_slice=None):
    # Compatibility shim: accepts either a DataFrame (new path) or parquet path (legacy path).
    if isinstance(member_source, pd.DataFrame):
        df = member_source.copy()
    else:
        df = pd.read_parquet(member_source)

    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()

    if 'dep_neighbor' not in df.columns and 'dep_neighbour' in df.columns:
        df['dep_neighbor'] = df['dep_neighbour']
    if 'dep_center' not in df.columns and 'dep_centre' in df.columns:
        df['dep_center'] = df['dep_centre']
    if 'ind_neighbor' not in df.columns and 'ind_neighbour' in df.columns:
        df['ind_neighbor'] = df['ind_neighbour']
    if 'ind_centre' not in df.columns and 'ind_centre' in df.columns:
        df['ind_centre'] = df['ind_centre']

    time_col = 'year' if 'year' in df.columns else 'time'
    if years is not None and time_col in df.columns:
        year_vals = pd.to_numeric(df['year'], errors='coerce') if time_col == 'year' else pd.to_datetime(df['time']).dt.year
        df = df[np.isin(year_vals, years)]

    if area_slice is not None:
        df = df[
            (df['lon'] >= area_slice['westlimit']) &
            (df['lon'] <= area_slice['eastlimit']) &
            (df['lat'] >= area_slice['southlimit']) &
            (df['lat'] <= area_slice['northlimit'])
        ]

    if 'bin_left' not in df.columns or 'bin_right' not in df.columns:
        intervals = pd.cut(df['ind_diff'], IND_VAR_BINS['cc'])
        df['bin_left'] = intervals.map(lambda iv: iv.left if pd.notna(iv) else np.nan)
        df['bin_right'] = intervals.map(lambda iv: iv.right if pd.notna(iv) else np.nan)
        df['bin_label'] = intervals.astype(str)

    statsdf = (
        df.groupby(['bin_left', 'bin_right'])['dep_diff']
        .agg(
            count='size',
            sum='sum',
            mean='mean',
            median='median',
            q25=lambda s: s.quantile(0.25),
            q75=lambda s: s.quantile(0.75),
            min='min',
            max='max',
        )
        .reset_index()
    )

    statsdf['sumsq'] = (
        df.groupby(['bin_left', 'bin_right'])['dep_diff']
        .apply(lambda s: np.square(s.to_numpy(dtype=np.float64)).sum())
        .values
    )
    variance = statsdf['sumsq'] / statsdf['count'] - np.square(statsdf['mean'])
    statsdf['std'] = np.sqrt(np.maximum(variance, 0.0))
    statsdf['se'] = statsdf['std'] / np.sqrt(statsdf['count'])
    statsdf['ci_lower'] = statsdf['mean'] - 1.96 * statsdf['se']
    statsdf['ci_upper'] = statsdf['mean'] + 1.96 * statsdf['se']
    statsdf['yerr_lower'] = statsdf['mean'] - statsdf['ci_lower']
    statsdf['yerr_upper'] = statsdf['ci_upper'] - statsdf['mean']
    statsdf['median_yerr_lower'] = statsdf['median'] - statsdf['q25']
    statsdf['median_yerr_upper'] = statsdf['q75'] - statsdf['median']

    intervals = pd.IntervalIndex.from_arrays(
        statsdf['bin_left'],
        statsdf['bin_right'],
        closed='right',
    )
    statsdf = statsdf.set_index(intervals).sort_index()

    return df, statsdf





# dfs = load_and_cache_all_coarsens(dep_var_name='tmax', 
#                                   ind_var_name='cc_loss', 
#                                   aggregation='annual_mean',
#                                   reset_caches=False)




def format_count(count):
    if count >= 1e6:
        return f'{count/1e6:.1f}M'
    if count >= 1e3:
        return f'{count/1e3:.1f}k'
    return f'{count:.0f}'


def plot_binned_results(
    ind_var_name,
    dep_var_name,
    aggregation,
    dfs,
    sname,
    coarsen_factor=None,
    years=None,
    stat='mean',
    area_slice=None,
    relative=False,
    print_stats=False,
):

    statsdf = dfs[coarsen_factor].copy()
    statsdf = statsdf.loc[~(statsdf['count']<1)]
    if relative:
        # Convert per-bin dep_diff stats to percent relative to that bin's
        # average dep_neighbor to avoid row-level divide-by-zero blowups.
        eps = 1e-12
        scale = np.where(np.abs(statsdf['dep_neighbor_mean']) > eps,
                         100.0 / statsdf['dep_neighbor_mean'],
                         np.nan)

        cols_to_scale = [
            'sum', 'mean', 'median', 'q25', 'q75', 'min', 'max',
            'std', 'se', 'ci_lower', 'ci_upper',
            'yerr_lower', 'yerr_upper',
            'median_yerr_lower', 'median_yerr_upper',
        ]
        for col in cols_to_scale:
            statsdf[col] = statsdf[col] * scale

    if stat not in statsdf.columns:
        raise ValueError(f"Unsupported stat '{stat}'. Available: {sorted(statsdf.columns.tolist())}")

    if print_stats:
        print('Key stats by bin:')
        print(f"stat column: {stat} | spread column: std")
        out = pd.DataFrame({
            'bin': [f'{int(interval.left)}-{int(interval.right)}' for interval in statsdf.index],
            'y': statsdf[stat].values,
            'y_ci95_lower': statsdf['ci_lower'].values,
            'y_ci95_upper': statsdf['ci_upper'].values,
            'std': statsdf['std'].values,
            'count': statsdf['count'].values,
            'dep_neighbor_mean': statsdf['dep_neighbor_mean'].values,
            'dep_center_mean': statsdf['dep_center_mean'].values,
        })
        print(out.to_string(index=False))

    fig, ax = plt.subplots(figsize=(10, 6))

    plot_kwargs = {'ax': ax, 'color': 'black', 'marker': 'o',
                'capsize': 0}
    if stat == 'mean':
        plot_kwargs['yerr'] = [statsdf['yerr_lower'], statsdf['yerr_upper']]
    elif stat == 'median':
        plot_kwargs['yerr'] = [statsdf['median_yerr_lower'], statsdf['median_yerr_upper']]

    statsdf[stat].plot(**plot_kwargs)


    xticklabels = [f'{int(interval.left)}-{int(interval.right)}' for interval in statsdf.index]

    if relative:
        ylabel = f'mean relative difference in {pretty[dep_var_name]} [%]'
    else:
        ylabel = f'{pretty[dep_var_name]} response [{units[dep_var_name]}]'

    ax.set_xlabel(f'{pretty[ind_var_name]} loss bin [%]', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xticklabels(['']+xticklabels+[''], rotation=0)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    yllim, yuplim = ax.get_ylim()
    ax.set_ylim(yllim, yuplim * 1.05)

    # add count annotations above markers
    markers = ax.get_lines()[0]
    _, y_upper = ax.get_ylim()
    for i, (x, y) in enumerate(zip(markers.get_xdata(), markers.get_ydata())):
        count = statsdf['count'].iloc[i]
        if not np.isnan(count):
            count_text = format_count(count)
            ax.text(
                x,
                y_upper * 0.95,
                count_text,
                ha='center',
                va='bottom',
                fontsize=10,
            )

    if coarsen_factor is not None:
        ax.set_title(f'coarsen_factor: {coarsen_factor}')

    os.makedirs(MWA_FIGDIR, exist_ok=True)
    suffix = '' if years is None else f"_years_{min(years)}-{max(years)}"
    rel_suffix = '_relative' if relative else ''
    png_path = f'{sname}{suffix}{rel_suffix}.png'
    fig.savefig(os.path.join(MWA_FIGDIR, png_path), dpi=400, bbox_inches='tight',
                facecolor='none')
    print(f'Saved figure to {os.path.join(MWA_FIGDIR, png_path)}')


    return fig, ax

def plot_map_results(
    ind_var_name,
    dep_var_name,
    aggregation,
    paired_dfs,
    sname,
    coarsen_factor=None,
    area_slice=None,
    ind_bin='90-100',
    show_box=False
):

    df = paired_dfs[coarsen_factor].copy()
    df['lon'] = df['lon'].round(0)
    df['lat'] = df['lat'].round(0)
    df['bin_left'] = pd.cut(df['ind_diff'], IND_VAR_BINS[ind_var_name]).map(lambda interval: float(interval.left) if pd.notna(interval) else np.nan)
    # select canopy cover loss bin
    interval = pd.Interval(left=int(ind_bin.split('-')[0]), right=int(ind_bin.split('-')[1]), closed='right')
    df = df[df['bin_left'] == interval.left]
    # take mean across years
    mdf = df.groupby(['lat', 'lon'])['dep_diff'].mean()
    cdf = df.groupby(['lat', 'lon'])['dep_diff'].count()

    cmap = plt.get_cmap('coolwarm')
    llim, ulim = mdf.quantile([0.05, 0.95])
    lim = max(abs(llim), abs(ulim))
    norm = plt.Normalize(vmin=-lim, vmax=lim)
    size_norm = plt.Normalize(vmin=cdf.min(), vmax=cdf.max())

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())

    mapped_colors = cmap(norm(mdf.values))
    sc = ax.scatter(
    mdf.index.get_level_values("lon"),
    mdf.index.get_level_values("lat"),
    facecolors="none",
    edgecolors=mapped_colors,  # Pass mapped RGBA colors to edges
    s=size_norm(cdf.values) * 250,
    linewidths=1.5,  # Plural 'linewidths' & slightly thicker for visibility
    alpha=1,
    )
    ax.coastlines()
    ctx.add_basemap(ax, crs=ccrs.PlateCarree(), 
                    source=ctx.providers.Esri.WorldGrayCanvas, alpha=1)
    # add colorbar
    cbar = plt.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='vertical',
                        shrink=0.5 )
    cbar.set_label(f'mean difference in\n{pretty[dep_var_name]} [{units[dep_var_name]}]', fontsize=10)
    ax.set_title('')

    if show_box and area_slice is not None:
        # Draw a rectangle around the specified area
        ax.add_patch(plt.Rectangle((area_slice['westlimit'], area_slice['southlimit']),
                                   area_slice['eastlimit'] - area_slice['westlimit'],
                                   area_slice['northlimit'] - area_slice['southlimit'],
                                   fill=False, edgecolor='black', linewidth=2, zorder=5))

    fig.savefig(os.path.join(MWA_FIGDIR, f'{sname}_map_{ind_bin}.png'), dpi=400, bbox_inches='tight')

def plot_hist_results(
    ind_var_name,
    dep_var_name,
    aggregation,
    paired_dfs,
    sname,
    coarsen_factor=None,
    ind_bin='90-100',
    bins=np.arange(-5, 5, 0.02),
    area_slice=None,

):

    df = paired_dfs[coarsen_factor].copy()
    df['bin_left'] = pd.cut(df['ind_diff'], IND_VAR_BINS[ind_var_name]).map(lambda interval: float(interval.left) if pd.notna(interval) else np.nan)
    df['bin_right'] = pd.cut(df['ind_diff'], IND_VAR_BINS[ind_var_name]).map(lambda interval: float(interval.right) if pd.notna(interval) else np.nan)

    # convert string to interval
    bin_left, bin_right = map(int, ind_bin.split('-'))
    bdf = df.where(df['bin_left'] == bin_left).where(df['bin_right'] == bin_right).dropna()

    fig, ax = plt.subplots(figsize=(10, 6))
    bdf['dep_diff'].plot.hist(ax=ax, color='steelblue', bins=bins, label=f'canopy cover loss bin: {ind_bin}')
    ax.set_ylim(bdf['dep_diff'].dropna().quantile(.001), bdf['dep_diff'].dropna().quantile(.999))
    # plot the median
    median = bdf['dep_diff'].median()
    ax.axvline(median, color='red', linestyle='--', label=f'Median: {median:.2f}')
    # add grid
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend()
    ax.set_xlabel(f'{pretty[ind_var_name]} loss bin [%]', fontsize=12)
    ax.set_ylabel(f'mean difference in {pretty[dep_var_name]} [{units[dep_var_name]}]', fontsize=12)
    ax.set_title(f'{pretty[dep_var_name]} ({aggregation.replace("_", " ")}) vs {pretty[ind_var_name]} - coarsen_factor: {coarsen_factor}')
    fig.savefig(os.path.join(MWA_FIGDIR, f'{sname}_hist_{ind_bin}.png'), dpi=400, bbox_inches='tight',
                facecolor='none')
    return fig, ax


def plot_hexbin_results(
    ind_var_name,
    dep_var_name,
    aggregation,
    coarsen_factor=None,
    years=None,
    area_slice=None,
    paired_dfs=None,
    sname=None,
    normalize_by_ind_diff=True,
    gridsize=30,
    cmap='viridis',
    reduce_C_function=np.mean,
    mincnt=1000,
    vmin=None,
    vmax=None
):


    df = paired_dfs[coarsen_factor].copy()
    if normalize_by_ind_diff:
        valid = df['ind_diff'] != 0
        cvals = (df.loc[valid, 'dep_diff'] / df.loc[valid, 'ind_diff']).to_numpy()
        xvals = df.loc[valid, 'ind_centre'].to_numpy()
        yvals = df.loc[valid, 'ind_neighbour'].to_numpy()

    else:
        cvals = df['dep_diff'].to_numpy()
        xvals = df['ind_centre'].to_numpy()
        yvals = df['ind_neighbour'].to_numpy()


    fig, ax = plt.subplots(figsize=(9, 8))
    hb = ax.hexbin(
        x=xvals,
        y=yvals,
        C=cvals,
        gridsize=gridsize,
        cmap=cmap,
        reduce_C_function=reduce_C_function,
        mincnt=mincnt,
        vmin=vmin,
        vmax=vmax
    )
    plt.colorbar(hb, ax=ax, label=f'{pretty[dep_var_name]} difference per 1% {pretty[ind_var_name]}', orientation='vertical')
    ax.set_xlabel(f'{pretty[ind_var_name]} in centre bin [%]', fontsize=12)
    ax.set_ylabel(f'{pretty[ind_var_name]} in neighbor bin [%]', fontsize=12)

    ## add a grid
    ax.grid(axis='both', linestyle='--', alpha=0.7)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    norm_label = 'normalized' if normalize_by_ind_diff else 'raw'
    ax.set_title(
        f'{dep_var_name} vs {ind_var_name} ({aggregation.replace("_", " ")}) '
        f'- coarsen_factor: {coarsen_factor} - {norm_label} hexbin'
    )

    fig.savefig(os.path.join(MWA_FIGDIR, f'{sname}_hexbin.png'), dpi=400, bbox_inches='tight')

    return fig, ax

def plot_dep_response_vs_ind_diff(
    ind_var_name,
    dep_var_name,
    aggregation,
    sname,
    coarsen_factor=None,
    years=None,
    area_slice=None,
    normalize_by_ind_diff=True,
    paired_dfs=None,
    round_digits=0,
    xbin_cutoff=10,
):

    
    df = paired_dfs[coarsen_factor].copy()
    if normalize_by_ind_diff:
        valid = df['ind_diff'] != 0
        response = df.loc[valid, 'dep_diff'] / df.loc[valid, 'ind_diff']
        ind_vals = df.loc[valid, 'ind_diff']
        quantifier = 'per 1% change '
    else:
        response = df['dep_diff']
        ind_vals = df['ind_diff']
        quantifier = ''

    cuts = pd.cut(df['ind_diff'], IND_VAR_BINS[ind_var_name])
    summary = response.groupby(cuts).agg(['mean', 'count', 'std'])
    summary['se'] = summary['std'] / np.sqrt(summary['count'])

    fig, ax = plt.subplots(figsize=(10, 6))
    # summary.plot(ax=ax, marker='o', color='steelblue')

    summary['mean'].plot(ax=ax, marker='o', color='black')



    ax.set_xlabel(f'{pretty[ind_var_name]} difference [{units[ind_var_name]}]')
    ax.set_ylabel(f'{pretty[dep_var_name]} difference {quantifier}')
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    ax.set_title('')

    mean_response = response.mean()
    unit = 'per 1% change' if normalize_by_ind_diff else 'difference'
    print(f'Average {pretty[dep_var_name]} response ({unit}): {mean_response.mean():.5f}')
    fig.savefig(os.path.join(MWA_FIGDIR, f'{sname}_dep_response_vs_ind_diff.png'), dpi=400, bbox_inches='tight')
    return fig, ax, summary


def plot_trend_results(
    ind_var_name,
    dep_var_name,
    aggregation,
    years,
    sname,
    paired_dfs,
    coarsen_factor=None,
    area_slice=None):



    df = paired_dfs[coarsen_factor].copy()
    # slice by area slice
    if area_slice is not None:
        df = df[
            (df['lon'] >= area_slice['westlimit']) &
            (df['lon'] <= area_slice['eastlimit']) &
            (df['lat'] >= area_slice['southlimit']) &
            (df['lat'] <= area_slice['northlimit'])
        ]
    
    # group by year and compute the mean of dep_diff
    dep_per_ccloss = df['dep_diff'] / df['ind_diff']
    trend_df = dep_per_ccloss.groupby(df.year).mean()

    fig, ax = plt.subplots(figsize=(10, 6))
    trend_df.plot(ax=ax, color='steelblue', marker='o')
    ax.set_xlabel('year', fontsize=12)
    ax.set_ylabel(f'mean {pretty[dep_var_name]} response per % {pretty[ind_var_name]}', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.set_title(f'{pretty[dep_var_name]} ({aggregation.replace("_", " ")}) vs {pretty[ind_var_name]} \n coarsen_factor: {coarsen_factor}')
    # ax.set_xticks(range(int(trend_df.index.min()), int(trend_df.index.max()) + 1, 3))

    fig.savefig(os.path.join(MWA_FIGDIR, f'{sname}_trend.png'), dpi=400, bbox_inches='tight')
    return fig, ax  



def load_binned_results(
    paired_dfs,
    dep_var_name,
    ind_var_name,
    aggregation,
    coarsen_factor=None,
    years=None,
    area_slice=None,
    relative=False,
    reset_caches=None,
):
    base_sname = f'{dep_var_name}_{aggregation}_vs_{ind_var_name}'


    time_dim = 'year' if aggregation != 'daily' else 'time'
    bins = IND_VAR_BINS[ind_var_name]

    dfs = {}
    for cf, df in paired_dfs.items():
        if not isinstance(df.index, pd.MultiIndex) and {time_dim, 'lat', 'lon'}.issubset(df.columns):
            df = df.set_index([time_dim, 'lat', 'lon'])

        if years is not None:
            time_vals = df.index.get_level_values(time_dim)
            year_ints = pd.to_datetime(time_vals).year if time_dim == 'time' else pd.to_numeric(time_vals, errors='coerce')
            df = df[np.isin(year_ints, years)]

        if area_slice is not None:
            lat = df.index.get_level_values('lat')
            lon = df.index.get_level_values('lon')
            in_box = (
                (lon >= area_slice['westlimit']) &
                (lon <= area_slice['eastlimit']) &
                (lat >= area_slice['southlimit']) &
                (lat <= area_slice['northlimit'])
            )
            df = df[in_box]

        if df.empty:
            continue

        binsr = pd.cut(df['ind_diff'], bins, include_lowest=False)
        summary = (
            df.groupby(binsr, observed=False)['dep_diff']
            .agg(
                count='size',
                sum='sum',
                mean='mean',
                median='median',
                q25=lambda s: s.quantile(0.25),
                q75=lambda s: s.quantile(0.75),
                min='min',
                max='max',
            )
            .rename_axis('bin_interval')
            .reset_index()
        )

        summary['bin_left'] = summary['bin_interval'].map(lambda interval: float(interval.left))
        summary['bin_right'] = summary['bin_interval'].map(lambda interval: float(interval.right))
        summary['sumsq'] = (
            df.groupby(binsr, observed=False)['dep_diff']
            .apply(lambda s: np.square(s.to_numpy(dtype=np.float64)).sum())
            .reindex(summary['bin_interval'])
            .to_numpy()
        )

        variance = summary['sumsq'] / summary['count'] - np.square(summary['mean'])
        summary['std'] = np.sqrt(np.maximum(variance, 0.0))
        summary['se'] = summary['std'] / np.sqrt(summary['count'])
        summary['ci_lower'] = summary['mean'] - 1.96 * summary['se']
        summary['ci_upper'] = summary['mean'] + 1.96 * summary['se']
        summary['yerr_lower'] = summary['mean'] - summary['ci_lower']
        summary['yerr_upper'] = summary['ci_upper'] - summary['mean']
        summary['median_yerr_lower'] = summary['median'] - summary['q25']
        summary['median_yerr_upper'] = summary['q75'] - summary['median']

        bin_means = (
            df.groupby(binsr, observed=False)
            .agg(
                dep_neighbor_mean=('dep_neighbour', 'mean'),
                dep_center_mean=('dep_centre', 'mean'),
            )
            .rename_axis('bin_interval')
            .reset_index()
        )
        statsdf = summary.merge(bin_means, on='bin_interval', how='left')

        intervals = pd.IntervalIndex.from_arrays(
            statsdf['bin_left'].to_numpy(dtype=float),
            statsdf['bin_right'].to_numpy(dtype=float),
            closed='right',
        )
        statsdf = statsdf.set_index(intervals).sort_index()

        if relative:
            eps = 1e-12
            scale = np.where(
                np.abs(statsdf['dep_neighbor_mean']) > eps,
                100.0 / statsdf['dep_neighbor_mean'],
                np.nan,
            )
            cols_to_scale = [
                'sum', 'mean', 'median', 'q25', 'q75', 'min', 'max',
                'std', 'se', 'ci_lower', 'ci_upper',
                'yerr_lower', 'yerr_upper',
                'median_yerr_lower', 'median_yerr_upper',
            ]
            for col in cols_to_scale:
                statsdf[col] = statsdf[col] * scale

        dfs[cf] = statsdf

    if not dfs:
        raise ValueError(f'No valid paired/binned data available for {base_sname}')

    return base_sname, dfs

def _get_res_label(cf, return_float=False):
    res = round(cf*ZZ_ORIGINAL_RES*100, 1) if cf is not None else round(ZZ_ORIGINAL_RES*100, 1)
    label = f'≈{res: .1f} km'
    if cf is None:
        label = label + ' (original)'
    if return_float:
        return res
    return label

def plot_mwa_results_all(
    ind_var_name,
    dep_var_name,
    aggregation,
    sname,
    dfs,
    years=None,
    stat='mean',
    area_slice=None,
    min_count_per_bin=20,
    print_summary=False,
    plot_resolution_corr=True,
    relative=False,
    print_stats=False,
    reset_caches=None,
    figsize=(14, 6),
    dpi=150,
):

    cfs = sorted(dfs.keys(), key=lambda value: -1 if value is None else value)
    if not cfs:
        raise ValueError(f'No valid parquet outputs to plot for {sname}')

    if not plot_resolution_corr:
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    else:
        fig, axes = plt.subplots(figsize=figsize, dpi=dpi, nrows=1, ncols=2,
                                 width_ratios=[3, 2], gridspec_kw={'wspace': 0.15})
        ax = axes[0]
    colors = plt.cm.magma(np.linspace(0.25, 0.75, len(cfs)))

    all_bins = set()
    for df in dfs.values():
        all_bins.update(df.index)
    sorted_bins = sorted(all_bins, key=lambda interval: (interval.left, interval.right))

    x = np.arange(len(sorted_bins))

    for i, cf in enumerate(cfs):
        df = dfs[cf].reindex(sorted_bins)

        res = _get_res_label(cf)

        if stat not in df.columns:
            raise ValueError(f"Unsupported stat '{stat}'. Available: {sorted(df.columns.tolist())}")

        yerr = None
        if stat == 'mean':
            yerr = [df['yerr_lower'].values, df['yerr_upper'].values]
        elif stat == 'median':
            yerr = [df['median_yerr_lower'].values, df['median_yerr_upper'].values]

        y = df[stat].values
        # Mask bins with insufficient count
        y = np.ma.masked_where(df['count'].values < min_count_per_bin, y)
        ax.errorbar(
            x,
            y,
            label=label,
            color=colors[i],
            alpha=0.85,
            yerr=yerr,
            capsize=2,
        )

        if print_summary:
            print(f'Coarsen factor: {cf}')
            print(df[['count', stat, 'yerr_lower', 'yerr_upper']].to_string())

        if print_stats:
            print(f'Key stats for coarsen factor {cf}:')
            out = pd.DataFrame({
                'bin': [f'{int(interval.left)}-{int(interval.right)}' for interval in sorted_bins],
                'y': df[stat].values,
                'std': df['std'].values,
                'count': df['count'].values,
                'dep_neighbor_mean': df['dep_neighbor_mean'].values,
                'dep_center_mean': df['dep_center_mean'].values,
            })
            print(out.to_string(index=False))


    xticklabels = [f'{int(interval.left)}-{int(interval.right)}' for interval in sorted_bins]

    ax.set_xlabel(f'{pretty[ind_var_name]} bin [{units[ind_var_name]}]', fontsize=12)
    if relative:
        ax.set_ylabel(f'mean relative difference in {pretty[dep_var_name]} [%]', fontsize=12)
    else:
        ax.set_ylabel(f'mean difference in {pretty[dep_var_name]} [{units[dep_var_name]}]', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels, rotation=0)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.legend(title='resolution', bbox_to_anchor=(.5, -.35), loc='lower center',
              ncols=len(cfs))
    ax.set_title(f'{pretty[dep_var_name]} ({aggregation.replace("_", " ")}) vs {pretty[ind_var_name]}', fontsize=14)
    fig.tight_layout()


    if plot_resolution_corr:
        ax2 = axes[1]
        psr = pd.Series(index=cfs, dtype=float)
        for i, cf in enumerate(cfs):
            df = dfs[cf]
            if relative:
                nmean = df['mean'].mean()
            else:
                # get normalised mean
                nmean = (df['mean'] / df.index.mid).mean()
            ax2.plot(nmean, cf if cf is not None else 1, 
                     marker='o', color=colors[i])
            psr.loc[cf if cf is not None else 1] = nmean

        ax2.grid(linestyle='--', alpha=0.7)
        if relative:
            ax2.set_xlabel(f'mean relative difference in\n{pretty[dep_var_name]} [%]', fontsize=12)
        else:
            ax2.set_xlabel(f'normalised mean difference in\n{pretty[dep_var_name]}\n[{units[dep_var_name]} per % canopy cover loss]', fontsize=12)
        ax2.set_ylabel('downsampleed resolution (km)', fontsize=12)




    os.makedirs(MWA_FIGDIR, exist_ok=True)
    suffix = '' if years is None else f"_years_{min(years)}-{max(years)}"
    rel_suffix = '_relative' if relative else ''
    png_path = f'{sname}_all_coarsen_factors{suffix}{rel_suffix}.png'
    fig.savefig(os.path.join(MWA_FIGDIR, png_path), dpi=400, bbox_inches='tight',
                facecolor='none')
    print(f'Saved figure to {os.path.join(MWA_FIGDIR, png_path)}')

    return fig, ax


def plot_mean_cc_response(dep_var_name, ind_var_name, aggregation, 
                          coarsen_factor=None, reset_caches=None):

    paired_dfs = load_and_cache_all_coarsens(
    dep_var_name=dep_var_name,
    ind_var_name=ind_var_name,
    aggregation=aggregation,
    reset_caches=reset_caches,
)

    df = paired_dfs[coarsen_factor].copy().astype(float)

    idx = pd.IndexSlice
    fig, ax = plt.subplots(figsize=(10, 6))
    bins = np.arange(0, 110, 10)
    ind_diff_bindex = pd.cut(df['ind_diff'], bins)
    mean_ind_cc_bindex = pd.cut(df['ind_neighbour_mean'], bins)

    cmap = plt.get_cmap('summer_r')
    norm = plt.Normalize(0, 100)

    mean_df = df.groupby(ind_diff_bindex)['dep_diff'].mean()
    mean_df_count = df.groupby(ind_diff_bindex)['dep_diff'].count()
    bin_df = df.groupby([ind_diff_bindex, mean_ind_cc_bindex]).mean()
    bin_df_count = df.groupby([ind_diff_bindex, mean_ind_cc_bindex]).count()

    mean_df = mean_df.loc[mean_df_count > 10]
    mean_df.plot(ax=ax, color='black', marker='o', zorder=1)

    bindex = bin_df.index.get_level_values(0).unique()
    for ind_neighbour_mean_bin in bindex:
        sr = bin_df.loc[idx[:, ind_neighbour_mean_bin], 'dep_diff']
        sr = sr.where(bin_df_count.loc[idx[:, ind_neighbour_mean_bin], 'dep_diff'] > 10)
        sr.plot(ax=ax, color=cmap(norm(ind_neighbour_mean_bin.mid)), 
                marker='o', zorder=0, markersize=4, lw=1)

    ax.set_xticks(range(len(mean_df.index)))
    xticklabels = [f'{int(interval.left)}-{int(interval.right)}' for interval in mean_df.index]
    ax.set_xticklabels(xticklabels, rotation=0)
    ax.set_xlabel(f'{pretty[ind_var_name]} loss bin [%]', fontsize=12)
    ax.set_ylabel(f'mean difference in {pretty[dep_var_name]} [{units[dep_var_name]}]', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha= 0.7)

    # add coarsen factor text
    if coarsen_factor is not None:
        ax.text(0.05, 0.97, f'coarsen_factor: {coarsen_factor}', transform=ax.transAxes,
                ha='left', va='top', fontsize=10, fontweight='bold')

    # add a color legend
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='vertical', shrink=0.5)
    cbar.set_label(f'mean {pretty[ind_var_name]} in neighbor [%]', fontsize=10)

    fig.savefig(os.path.join(MWA_FIGDIR, f'{dep_var_name}_{aggregation}_vs_{ind_var_name}_mean_cc_response.png'), dpi=400, bbox_inches='tight')



def plot_coarsen_effect(paired_dfs, dep_var_name, ind_var_name, aggregation):
    rdf = pd.DataFrame()
    for cf in paired_dfs.keys():
        df = paired_dfs[cf].copy()

        response = df['dep_diff'] / df['ind_diff']


        valid = df['ind_diff'] != 0
        response = df.loc[valid, 'dep_diff'] / (df.loc[valid, 'ind_diff'] * 0.1)
        ind_vals = df.loc[valid, 'ind_diff']
        quantifier = 'per 10% change '
        
        res = round(_get_res_label(cf, return_float=True), 2)
        rdf.loc[res, 'mean'] = response.mean()
        rdf.loc[res, 'std'] = response.std()
        rdf.loc[res, 'count'] = response.count()
        rdf.loc[res, 'se'] = response.std() / np.sqrt(response.count())

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(rdf.index, rdf['mean'], marker='o', color='black', label='mean response')
    ax.set_xlabel('resolution (km)', fontsize=12)
    ax.set_ylabel(f'mean {pretty[dep_var_name]} response per 10% {pretty[ind_var_name]} loss', fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    ax.set_yscale('linear')

    fig.savefig(os.path.join(MWA_FIGDIR, f'{dep_var_name}_{aggregation}_vs_{ind_var_name}_coarsen_effect.png'), dpi=400, bbox_inches='tight')




def make_all_plots(ind_var_name, dep_var_name, aggregation, years=None,
                   area_slice=None, reset_caches=None):

    paired_dfs = load_and_cache_all_coarsens(

        dep_var_name=dep_var_name,
        ind_var_name=ind_var_name,
        aggregation=aggregation,
        reset_caches=reset_caches,
        years=years
    )

    sname, dfs = load_binned_results(
            paired_dfs=paired_dfs,
            dep_var_name=dep_var_name,
            ind_var_name=ind_var_name,
            aggregation=aggregation,
            years=years,
            area_slice=area_slice,
            reset_caches=reset_caches,
        )


    # plot_mwa_results_all(
    #     ind_var_name=ind_var_name,
    #     dep_var_name=dep_var_name,
    #     aggregation=aggregation,
    #     years=years,
    #     sname=sname,
    #     dfs=dfs,
    #     stat='mean',
    #     area_slice=area_slice,
    #     plot_resolution_corr=False,
    #     print_summary=True,
    #     min_count_per_bin=20,
    #     relative=False,
    #     print_stats=True,
    #     reset_caches=reset_caches,
    #     figsize = (12,5),
    #     dpi=300,

    # )




    # plot_binned_results(
    #     ind_var_name=ind_var_name,
    #     dep_var_name=dep_var_name,
    #     aggregation=aggregation,
    #     years=years,
    #     stat='mean',
    #     dfs=dfs,
    #     sname=sname,
    #     area_slice=area_slice,
    #     relative=False,
    #     print_stats=True,
    #     coarsen_factor=None
    # )


    # plot_dep_response_vs_ind_diff(
    #     paired_dfs=paired_dfs,
    #     sname=sname,
    #     coarsen_factor=None,
    #     ind_var_name=ind_var_name,
    #     dep_var_name=dep_var_name,
    #     aggregation=aggregation,
    #     years=years,
    #     area_slice=area_slice,
    #     normalize_by_ind_diff=True,
    #     round_digits=0,
    # )

    # plot_map_results(
    #     ind_var_name=ind_var_name,
    #     dep_var_name=dep_var_name,
    #     paired_dfs=paired_dfs,
    #     sname=sname,
    #     aggregation=aggregation,
    #     ind_bin=top_bins[ind_var_name],
    #     show_box=False,
    #     area_slice=area_slice,
    # )

    # plot_trend_results(
    #     ind_var_name=ind_var_name,
    #     dep_var_name=dep_var_name,
    #     paired_dfs=paired_dfs,
    #     sname=sname,
    #     aggregation=aggregation,
    #     area_slice=area_slice,
    #     years=years,
    #     coarsen_factor=None
    # )
    

    # plot_hexbin_results(
    #     ind_var_name=ind_var_name,
    #     dep_var_name=dep_var_name,
    #     aggregation=aggregation,
    #     sname=sname,
    #     paired_dfs=paired_dfs,
    #     coarsen_factor=2,
    #     years=years,
    #     area_slice=area_slice,
    #     normalize_by_ind_diff=True,
    #     gridsize=15,
    #     cmap='viridis',
    #     reduce_C_function=np.mean,
    #     mincnt=75,
    #     vmin=None,
    #     vmax=None
    # )   

    plot_coarsen_effect(
        paired_dfs=paired_dfs,
        ind_var_name=ind_var_name,
        dep_var_name=dep_var_name,
        aggregation=aggregation

    )


make_all_plots(
    ind_var_name='cc',
    dep_var_name='lst',
    aggregation='annual_mean',
    years=None,#[2003, 2004, 2005, 2006, 2007],
    reset_caches=False,
    area_slice=None
)

# make_all_plots(
#     ind_var_name='cc',
#     dep_var_name='heatwaves_gapfilled',
#     aggregation='annual_sum',
#     years=None,
#     reset_caches=False,
#     area_slice=RESULTS_BBOX
# )

# make_all_plots(
#     ind_var_name='cc',
#     dep_var_name='absthresh_heatwaves',
#     aggregation='annual_sum',
#     years=None,
#     reset_caches=False,
#     area_slice=None
# )

#%%
# make_all_plots(
#     ind_var_name='cc',
#     dep_var_name='warmest_days',
#     aggregation='annual_mean',
#     years=None,
#     reset_caches=False,
#     area_slice=None
# )


#%%

ind_var_name = 'cc'
dep_var_name = 'lst'

years = None
aggregation = 'annual_mean'
reset_caches = False
area_slice = RESULTS_BBOX

paired_dfs = load_and_cache_all_coarsens(
    dep_var_name=dep_var_name,
    ind_var_name=ind_var_name,
    aggregation=aggregation,
    reset_caches=reset_caches,
)

sname, dfs = load_binned_results(
    paired_dfs=paired_dfs,
    dep_var_name=dep_var_name,
    ind_var_name=ind_var_name,
    aggregation=aggregation,
    years=years,
    area_slice=area_slice,
    reset_caches=reset_caches,
)


#%%

#%%
paired_dfs = load_and_cache_all_coarsens(
    dep_var_name=dep_var_name,
    ind_var_name=ind_var_name,
    aggregation=aggregation,
    reset_caches=reset_caches,
)



coarsen_factor = 5
df = paired_dfs[coarsen_factor].copy().astype(float)

use_max_or_mean_dep_diff = 'mean'  # or 'max'
if use_max_or_mean_dep_diff == 'max':
    dep_col_name = 'dep_diff'
elif use_max_or_mean_dep_diff == 'mean':
    df['dep_mean_diff'] =  df['dep_centre'] - df['dep_neighbour_mean']
    dep_col_name = 'dep_mean_diff'


idx = pd.IndexSlice
fig, ax = plt.subplots(figsize=(10, 6))
bins = np.arange(0, 110, 10)
ind_diff_bindex = pd.cut(df['ind_diff'], bins)
mean_ind_cc_bindex = pd.cut(df['ind_neighbour_mean'], bins)

cmap = plt.get_cmap('summer_r')
norm = plt.Normalize(0, 100)

mean_df = df.groupby(ind_diff_bindex)[dep_col_name].mean()
mean_df_count = df.groupby(ind_diff_bindex)[dep_col_name].count()
bin_df = df.groupby([ind_diff_bindex, mean_ind_cc_bindex]).mean()
bin_df_count = df.groupby([ind_diff_bindex, mean_ind_cc_bindex]).count()

mean_df = mean_df.loc[mean_df_count > 10]
mean_df.plot(ax=ax, color='black', marker='o', zorder=1)

bindex = bin_df.index.get_level_values(0).unique()
for ind_neighbour_mean_bin in bindex:
    sr = bin_df.loc[idx[:, ind_neighbour_mean_bin], dep_col_name]
    sr = sr.where(bin_df_count.loc[idx[:, ind_neighbour_mean_bin], dep_col_name] > 10)
    sr.plot(ax=ax, color=cmap(norm(ind_neighbour_mean_bin.mid)), 
            marker='o', zorder=0, markersize=4, lw=1)

ax.set_xticks(range(len(mean_df.index)))
xticklabels = [f'{int(interval.left)}-{int(interval.right)}' for interval in mean_df.index]
ax.set_xticklabels(xticklabels, rotation=0)
ax.set_xlabel(f'{pretty[ind_var_name]} loss bin [%]', fontsize=12)
ax.set_ylabel(f'mean difference in {pretty[dep_var_name]} [{units[dep_var_name]}]', fontsize=12)
ax.grid(axis='y', linestyle='--', alpha= 0.7)

# add coarsen factor text
if coarsen_factor is not None:
    ax.text(0.05, 0.97, f'coarsen_factor: {coarsen_factor}', transform=ax.transAxes,
            ha='left', va='top', fontsize=10, fontweight='bold')

# add a color legend
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = plt.colorbar(sm, ax=ax, orientation='vertical', shrink=0.5)
cbar.set_label(f'mean {pretty[ind_var_name]} in neighbor [%]', fontsize=10)

#%%
# import scipy.stats as stats

# for coarsen_factor in COARSEN_FACTORS:
#     print(f'~~~~~~~~~~~~~~ Coarsen factor: {coarsen_factor} ~~~~~~~~~~~~~')
#     df = paired_dfs[coarsen_factor].copy().astype(float)
#     diff = (df['elev_centre'] - df['elev_neighbour']).abs()

#     df = df.loc[diff < 50]

#     t_stat, p_val = stats.ttest_rel(df['elev_neighbour'], df['elev_centre'], alternative='two-sided')

#     if p_val < 0.05:
#         print(f"The mean of elev_neighbour is significantly different from the mean of elev_centre (p-value: {p_val:.4f})")
#         mean_diff = df['elev_neighbour'].mean() - df['elev_centre'].mean()
#         if mean_diff > 0:
#             t_stat, p_val = stats.ttest_rel(df['elev_neighbour'], df['elev_centre'], alternative='greater')
#             if p_val < 0.05:
#                 print(f"The mean of elev_neighbour is significantly greater than the mean of elev_centre (p-value: {p_val:.4f})")
#         elif mean_diff < 0:
#             t_stat, p_val = stats.ttest_rel(df['elev_neighbour'], df['elev_centre'], alternative='less')
#             if p_val < 0.05:
#                 print(f"The mean of elev_neighbour is significantly less than the mean of elev_centre (p-value: {p_val:.4f})")
#         else:
#             print(f"The mean of elev_neighbour is not significantly different from the mean of elev_centre (p-value: {p_val:.4f})")
#     else:
#         print(f"There is no significant difference between the means of elev_neighbour and elev_centre (p-value: {p_val:.4f})")

#     print(f"Mean of elev_neighbour: {df['elev_neighbour'].mean():.4f}, Mean of elev_centre: {df['elev_centre'].mean():.4f}")


#%% era5 plot
paired_dfs = load_and_cache_all_coarsens(

    dep_var_name='tmax_era5',
    ind_var_name='cc',
    aggregation='annual_mean',
    reset_caches=False,
    years=None,
    coarsen_factors=[None]
)

sname, dfs = load_binned_results(
        paired_dfs=paired_dfs,
        dep_var_name='tmax_era5',
        ind_var_name='cc',
        aggregation='annual_mean',
        years=None,
        area_slice=None,
        reset_caches=False,
    )


plot_binned_results(
    ind_var_name='cc',
    dep_var_name='tmax_era5',
    aggregation='annual_mean',
    years=None,
    stat='mean',
    dfs=dfs,
    sname=sname,
    area_slice=None,
    relative=False,
    print_stats=True,
    coarsen_factor=None
)
