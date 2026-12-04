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
from constants import STORAGE_DIR

HEX_SPACING_DEGREES = 5

amazon_basin= get_amazon_basin_mask(buffer_km=0)
amazon_basin_mask = amazon_basin['raster']
amazon_basin_outline = amazon_basin['vector']
#%%
def hex_points(amazon_basin_mask, spacing_degrees=HEX_SPACING_DEGREES, plot_figure=False):
    """create a hexagonal distribution of points that cover the amazon basin
    with a given spacing"""

    mask = amazon_basin_mask.dropna(dim='lat', how='all').dropna(dim='lon', how='all')

    minlat, maxlat = round(mask.lat.min().item()), round(mask.lat.max().item())
    minlon, maxlon = round(mask.lon.min().item()), round(mask.lon.max().item())

    # create hexagonal grid of points
    spacing_degrees = 5
    x_i = 0
    y_i = 0

    dx = spacing_degrees
    dy = spacing_degrees * np.sqrt(3) / 2

    points = []

    for y_i, lat in enumerate(np.arange(minlat - dy*.5, maxlat + dy*1.5, dy)):
        offset = (y_i % 2) * dx / 2

        for lon in np.arange(minlon- dx*.5, maxlon + dx*1.5, dx):
            points.append(Point(lon + offset, lat))

    hexgrid = gpd.GeoDataFrame(geometry=points, crs="EPSG:4326")

    # create a hexagon (not a circle) around each point
    hexes = []
    for point in hexgrid.geometry:
        poly = Polygon([
            (point.x + dx , point.y),
            (point.x + dx / 2, point.y + dy),
            (point.x - dx / 2, point.y + dy),
            (point.x - dx, point.y),
            (point.x - dx / 2, point.y - dy),
            (point.x + dx / 2, point.y - dy)
        ])
        hexes.append(poly)

    hexgrid['geometry'] = hexes
    names = [f'lon{x:.1f}_lat{y:.1f}' for x, y in zip(hexgrid.geometry.centroid.x, hexgrid.geometry.centroid.y)]
    hexgrid['name'] = names
    hexgrid['centroid'] = hexgrid.geometry.centroid

    return hexgrid

def generate_hex_masks(plot_figure=False, spacing_degrees=5, recalculate=False):
    if recalculate:
        hexgrid = hex_points(amazon_basin_mask, spacing_degrees=spacing_degrees, plot_figure=True)

        hexmask_regionmask = regionmask.Regions(hexgrid.geometry, names=hexgrid.name)
        hexmask = hexmask_regionmask.mask_3D_frac_approx(amazon_basin_mask)
        hexmask.coords['region'] = hexgrid.name

        hexmask_in_regions = xr.where((hexmask==1) & (amazon_basin_mask.notnull()), 1, 0).sum(['lat', 'lon']) > 0
        hexmask_in = hexmask.loc[{'region': hexmask_in_regions}]
        hexmask_in.to_zarr(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_mask.zarr', mode='w')

        hexgrid_in = hexgrid.loc[hexgrid.name.isin(hexmask_in.region.values)] 
        hexgrid_in.to_parquet(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_in.parquet', index=False)
    else:
        hexmask_in = xr.open_zarr(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_mask.zarr')['mask']
        hexgrid_in = gpd.read_parquet(STORAGE_DIR+'cc_grf/hexgrid/hexgrid_in.parquet')

    if plot_figure:
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(projection=ccrs.PlateCarree())
        hexmask_in.sum('region').plot(ax=ax, add_colorbar=False)
        amazon_basin_outline.plot(ax=ax, color='red', linewidth=1, alpha=.5)
        hexgrid_in.boundary.plot(ax=ax, color='black', linewidth=0.5)
        # plot centroid points from hexgrid_in
        hexgrid_in.centroid.plot(color='red', ax=ax)
        ax.set_title('')
        # set limits to amazon basin outlin + buffer
        buffer = 7
        ax.set_extent([amazon_basin_outline.total_bounds[0] - buffer, amazon_basin_outline.total_bounds[2] + buffer,
                        amazon_basin_outline.total_bounds[1] - buffer, amazon_basin_outline.total_bounds[3] + buffer], crs=ccrs.PlateCarree())
        fig.savefig()
    return hexmask_in, hexgrid_in

hexmask_in, hexgrid_in = generate_hex_masks(plot_figure=False, spacing_degrees=HEX_SPACING_DEGREES, recalculate=False)

#%%
