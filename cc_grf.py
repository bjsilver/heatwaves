#%%
import xarray as xr
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon
import numpy as np
from ufuncs import get_amazon_basin_mask
import regionmask
import matplotlib.pyplot as plt
import contextily as ctx
import cartopy.crs as ccrs
from constants import STORAGE_DIR, MWA_DIR, HANSEN_DIR, ELEV_PATH
from ufuncs import _load_canopy_cover_and_loss
import os
from obs_data import define_local_azimuthal_projection
from pyproj import Transformer
from tqdm import tqdm

HEX_SPACING_DEGREES = 3
LAND_FRACTION_THRESHOLD = 0.75
HEX_SPACING_KM = 300

amazon_basin= get_amazon_basin_mask(buffer_km=0)
amazon_basin_mask = amazon_basin['raster']
amazon_basin_outline = amazon_basin['vector']

az_crs = define_local_azimuthal_projection(recalculate=False)
az_to_ll_transformer = Transformer.from_crs(az_crs, "EPSG:4326", always_xy=True)
ll_to_az_transformer = Transformer.from_crs("EPSG:4326", az_crs, always_xy=True)

spacing_km = HEX_SPACING_KM
amazon_basin_outline_az = amazon_basin_outline.to_crs(az_crs)

def create_hexagon(point, dx, dy):
    poly = Polygon([
        (point.x + dx , point.y),
        (point.x + dx / 2, point.y + dy),
        (point.x - dx / 2, point.y + dy),
        (point.x - dx, point.y),
        (point.x - dx / 2, point.y - dy),
        (point.x + dx / 2, point.y - dy)
    ])
    return poly




def hex_points(spacing_km):

    minx, maxx = amazon_basin_outline_az.bounds[['minx', 'maxx']].values[0]
    miny, maxy = amazon_basin_outline_az.bounds[['miny', 'maxy']].values[0]

    # create hexagonal grid of points
    x_i = 0
    y_i = 0

    dx = spacing_km*1000
    dy = spacing_km*1000 * np.sqrt(3) / 2

    points = []
    names = []
    for y_i, y in enumerate(np.arange(miny - dy*.5, maxy + dy*1.5, dy)):
        offset = (y_i % 2) * dx / 2
        row = y_i + 27
        row_name = ''
        while row:
            row, letter = divmod(row - 1, 26)
            row_name = chr(ord('a') + letter) + row_name

        for x_i, x in enumerate(np.arange(minx- dx*.5, maxx + dx*1.5, dx)):
            points.append(Point(x + offset, y))
            names.append(f'{row_name}{x_i:02d}')

    hexgrid = gpd.GeoDataFrame(geometry=points, crs=az_crs)

    # create a hexagon around each point
    hexes = []
    for point in hexgrid.geometry:

        poly = create_hexagon(point, dx, dy)
        hexes.append(poly)

    hexgrid['geometry'] = hexes

    hexgrid['centroid_xy'] = hexgrid.geometry.centroid
    hexgrid['centroid_ll'] = hexgrid['centroid_xy'].apply(lambda p: Point(az_to_ll_transformer.transform(p.x, p.y)))
    hexgrid['name'] = names

    # convert back to lat/lon
    hexgrid_ll = hexgrid.to_crs("EPSG:4326")
    return hexgrid_ll

def make_hex_mask(amazon_basin_mask, spacing_km, recalculate=False):
    hexgrid = hex_points(spacing_km=spacing_km)
    if recalculate:
        hexmask_regionmask = regionmask.Regions(hexgrid.geometry, names=hexgrid.name)
        hexmask = hexmask_regionmask.mask_3D(amazon_basin_mask)
        hexmask.coords['region'] = hexgrid.name
        hexmask.to_zarr(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_mask.zarr', mode='w')
    else:
        hexmask = xr.open_zarr(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_mask.zarr')['mask']
        if not np.array_equal(hexmask.region.values, hexgrid.name.values):
            raise ValueError("Cached hexagon IDs do not match the grid; use recalculate=True.")
    return hexmask, hexgrid

def generate_hex_masks(amazon_basin_mask, spacing_km, plot_figure=False, recalculate=False):
    if recalculate:

        hexmask, hexgrid = make_hex_mask(amazon_basin_mask, spacing_km=spacing_km, recalculate=recalculate)
        hexmask_in_regions = xr.where((hexmask==1) & (amazon_basin_mask.notnull()), 1, 0).sum(['lat', 'lon']) > 0
        hexmask_in = hexmask.loc[{'region': hexmask_in_regions}]

        # make land mask
        landmask_regionmask = regionmask.defined_regions.natural_earth_v5_1_2.land_10
        landmask = landmask_regionmask.mask(amazon_basin_mask)
        
        # calculate land fraction for each hexagon
        hex_sum = hexmask_in.sum(['lat', 'lon'])
        land_sum = hexmask_in.where(landmask.notnull()).sum(['lat', 'lon'])
        land_frac = (land_sum / hex_sum).compute()
        land_in = land_frac.loc[land_frac > LAND_FRACTION_THRESHOLD].region.values
        hexmask_in = hexmask_in.loc[{'region':land_in}]

        hexmask_in.to_zarr(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_mask_in.zarr', mode='w')

        hexgrid_in = hexgrid.loc[hexgrid.name.isin(hexmask_in.region.values)] 
        hexgrid_in.to_parquet(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_in.parquet', index=False)
    else:
        hexmask_in = xr.open_zarr(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_mask_in.zarr')['mask']
        hexgrid_in = gpd.read_parquet(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_in.parquet')
        if (not np.array_equal(hexmask_in.region.values, hexgrid_in.name.values)
                or not hexgrid_in.name.is_unique
                or not hexgrid_in.name.isin(hex_points(spacing_km).name).all()):
            raise ValueError("Cached hexagon IDs do not match the grid; use recalculate=True.")

    if plot_figure:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(projection=ccrs.PlateCarree())
        hexmask_sum = hexmask_in.sum('region')
        hexmask_sum.where(hexmask_sum > 0).plot.imshow(ax=ax, add_colorbar=False)
        amazon_basin_outline.plot(ax=ax, color='red', linewidth=1, alpha=.5)
        hexgrid_in.boundary.plot(ax=ax, color='black', linewidth=0.5)
        # plot centroid points from hexgrid_in
        hexgrid_in['centroid_ll'].plot(color='red', ax=ax)
        ax.set_title('')
        # set limits to amazon basin outlin + buffer
        buffer = 7
        ax.set_extent([amazon_basin_outline.total_bounds[0] - buffer, amazon_basin_outline.total_bounds[2] + buffer,
                        amazon_basin_outline.total_bounds[1] - buffer, amazon_basin_outline.total_bounds[3] + buffer], crs=ccrs.PlateCarree())
        ax.coastlines()
        fig.savefig(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_in_map.png', dpi=300, bbox_inches='tight')
    return hexmask_in, hexgrid_in

def drop_useless_coords(da):
    for useless_coord in ['band', 'spatial_ref']:
        if useless_coord in da.coords:
            da = da.drop_vars(useless_coord)
    return da

def load_label_var(label_var_name):
    if label_var_name == 'lst':
        label_var = xr.open_zarr(STORAGE_DIR +'lst/day/annual_mean/annual_mean_lst.zarr')['lst']

    label_var = drop_useless_coords(label_var)
    label_var.name = label_var_name
    return label_var

def load_feat_var(feat_var_name):
    if feat_var_name == 'cc':
        feat_var, _ = _load_canopy_cover_and_loss()
    elif feat_var_name == 'cc_loss':
        _, feat_var = _load_canopy_cover_and_loss()
    elif feat_var_name == 'cc_bisq_20px':
        feat_var = xr.open_zarr(HANSEN_DIR+'cc_bisquare_filtered_20px.zarr')['cc']
    elif feat_var_name == 'cc_loss_bisq_20px':
        feat_var = xr.open_zarr(HANSEN_DIR+'cc_loss_bisquare_filtered_20px.zarr')['cc_loss']
    elif feat_var_name == 'elevation':
        feat_var = xr.open_dataset(ELEV_PATH)['elevation']
    feat_var.name = feat_var_name
    return feat_var

def assemble_input_data(label_var_name, feat_var_names):

    label_var = load_label_var(label_var_name)
    variables = label_var.to_dataset()
    for feat_var_name in feat_var_names:
        feat_var = load_feat_var(feat_var_name)
        feat_var = drop_useless_coords(feat_var)
        for coord in feat_var.coords:
            if coord in label_var.coords:
                feat_var = feat_var.assign_coords({coord: label_var[coord]})

        variables[feat_var_name] = feat_var
    return variables

def build_input_data(hexmask, variables, recalculate=False):
    for name in tqdm(hexmask.region.values, total=len(hexmask.region.values)):
        spath = STORAGE_DIR+f'cc_grf/input_data/{name}.parquet'
        if not recalculate and os.path.exists(spath):
            continue
        hxm = hexmask.loc[{'region':name}]
        hxm = hxm.where(hxm==1).dropna('lat', how='all').dropna('lon', how='all')
        var_hex = variables.where(hxm == 1)

        df = var_hex.stack(latlon=('lat', 'lon')).to_dataframe()
        df = df[list(var_hex.data_vars)]
        df = df.dropna()

        df.to_parquet(spath)

    print('input data built')


def calculate_weights(hexmask, hexgrid, recalculate=False):
    # spath = STORAGE_DIR+'cc_grf/hexgrid/weights.zarr'
    if recalculate:
        # hex_weights = xr.DataArray(0.0, dims=hexmask.dims, coords=hexmask.coords, name='weights')
        for name in tqdm(hexgrid.index, total=len(hexgrid)):
            print(f'Calculating bisquare weights for hexagon {name}')
            df = pd.read_parquet(STORAGE_DIR+f'cc_grf/input_data/{name}.parquet')
            lat = df.index.get_level_values('lat').values
            lon = df.index.get_level_values('lon').values
            # transform lat/lon to azimuthal coordinates
            xy_coords = ll_to_az_transformer.transform(lon, lat)
            df['x'] = xy_coords[0]
            df['y'] = xy_coords[1]

            # get the bisquare distance from centroid weights
            centroid = hexgrid.loc[name, 'centroid_xy']
            h = HEX_SPACING_KM * 1000

            dx = abs(df['x'] - centroid.x)
            dy = abs(df['y'] - centroid.y)
            weights = np.maximum(0, 1 - np.maximum(2*dy/(np.sqrt(3)*h), dx/h + dy/(np.sqrt(3)*h)))

            # covert to 2d numpy
            # distance_array = xr.DataArray(weights.loc[2003].values, dims=['points'], coords={'points': df.loc[2003].index})
            # distance_array = distance_array.unstack('points')
            # # add the region coord to distance array
            # distance_array = distance_array.expand_dims({'region':[name]})

            # hex_weights.loc[distance_array.coords] += distance_array
            # df['weights'] = weights
            weights_df = pd.DataFrame({'weights': weights}, index=df.index)
            weights_df.to_parquet(STORAGE_DIR+f'cc_grf/input_data/{name}_weights.parquet')

        # Save the weights to a zarr file
        # hex_weights.to_zarr(spath, mode='w')

#%%
label_var_name = 'lst'
feat_var_names = ['cc', 'cc_loss', 'cc_bisq_20px', 'cc_loss_bisq_20px', 'elevation']
hexmask, hexgrid = generate_hex_masks(amazon_basin_mask, spacing_km=HEX_SPACING_KM, recalculate=False, plot_figure=False)
variables = assemble_input_data(label_var_name, feat_var_names)
hexgrid = hexgrid.set_index('name')


build_input_data(hexmask, variables, recalculate=False)
calculate_weights(hexmask, hexgrid, recalculate=False)
#%%

name = hexgrid.index[50]
df = pd.read_parquet(STORAGE_DIR+f'cc_grf/input_data/{name}.parquet')
weights_df = pd.read_parquet(STORAGE_DIR+f'cc_grf/input_data/{name}_weights.parquet')
df['weights'] = weights_df['weights']