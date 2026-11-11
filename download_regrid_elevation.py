#%%
import os
from pathlib import Path
import numpy as np
import xarray as xr
from constants import STORAGE_DIR, HANSEN_DIR
import xesmf as xe


# NOAA GLOBE tile bounds (lon_min, lon_max, lat_min, lat_max).
_TILE_BOUNDS = {
    "A": (-180, -90,  50,  90),
    "B": ( -90,   0,  50,  90),
    "C": (   0,  90,  50,  90),
    "D": (  90, 180,  50,  90),

    "E": (-180, -90,   0,  50),
    "F": ( -90,   0,   0,  50),
    "G": (   0,  90,   0,  50),
    "H": (  90, 180,   0,  50),

    "I": (-180, -90, -50,   0),
    "J": ( -90,   0, -50,   0),
    "K": (   0,  90, -50,   0),
    "L": (  90, 180, -50,   0),

    "M": (-180, -90, -90, -50),
    "N": ( -90,   0, -90, -50),
    "O": (   0,  90, -90, -50),
    "P": (  90, 180, -90, -50),
}

def open_globe_tile(
    file_path,
    tile_letter=None,
    cols=10800,
    dtype="<i2",
    missing_below=-500,
    name="elevation",
):
    """Open a NOAA GLOBE binary tile as a lat/lon xarray.DataArray.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to a tile file such as 'a10g' or 'f10g'.
    tile_letter : str, optional
        Tile letter A-P. If omitted, inferred from the first character of file name.
    cols : int, default 10800
        Number of columns in the tile.
    dtype : str or numpy.dtype, default '<i2'
        Binary dtype for the input tile values.
    missing_below : int or float, default -500
        Values below or equal to this threshold are converted to NaN.
    name : str, default 'elevation'
        Name of the returned DataArray.

    Returns
    -------
    xarray.DataArray
        Elevation tile with dimensions ('lat', 'lon') and pixel-center coordinates.
    """
    path = Path(file_path)

    if tile_letter is None:
        if not path.name:
            raise ValueError("Could not infer tile letter from an empty file name.")
        tile_letter = path.name[0]

    tile_letter = str(tile_letter).upper()
    if tile_letter not in _TILE_BOUNDS:
        valid = ", ".join(sorted(_TILE_BOUNDS))
        raise ValueError(f"Unknown tile letter '{tile_letter}'. Expected one of: {valid}")

    lon_min, lon_max, lat_min, lat_max = _TILE_BOUNDS[tile_letter]

    values = np.fromfile(path, dtype=dtype)
    if values.size % cols != 0:
        raise ValueError(
            f"Tile has {values.size} values, which cannot be reshaped with cols={cols}."
        )

    rows = values.size // cols
    data = values.reshape(rows, cols).astype(np.float32)
    data[data <= missing_below] = np.nan

    # Build pixel-center coordinates from bounds and shape.
    lon_step = (lon_max - lon_min) / cols
    lat_step = (lat_max - lat_min) / rows
    lons = lon_min + (np.arange(cols) + 0.5) * lon_step
    lats = lat_max - (np.arange(rows) + 0.5) * lat_step

    da = xr.DataArray(
        data,
        dims=("lat", "lon"),
        coords={"lat": lats, "lon": lons},
        name=name,
        attrs={
            "units": "m",
            "long_name": "Global Land One-km Base Elevation",
            "source": "NOAA GLOBE",
            "tile": tile_letter,
            "lon_min": lon_min,
            "lon_max": lon_max,
            "lat_min": lat_min,
            "lat_max": lat_max,
        },
    )

    da = da.sortby("lat", ascending=True)  # ensure lat is ascending for consistency

    return da


#%%

da1 = open_globe_tile(Path(STORAGE_DIR) / "../elevation/f10g")
da2 = open_globe_tile(Path(STORAGE_DIR) / "../elevation/j10g")
da = xr.concat([da2, da1], dim="lat")

# open zarr template
template = xr.open_zarr(HANSEN_DIR+'hansen_tc_2000_2024_rechunked.zarr')
template = template.isel(time=0)

# slice da by template limits
da = da.sel(lat=slice(template.lat.min()-.1, template.lat.max()+.1),
             lon=slice(template.lon.min()-.1, template.lon.max()+.1))
#%%
# create and save regridder weights
regridder = xe.Regridder(da, template, "bilinear", reuse_weights=False)
regridder.to_netcdf(STORAGE_DIR+"../elevation/orig_resolution_regridded/elevation_regrid_weights.nc")

#%%
if os.path.exists(STORAGE_DIR+"../elevation/orig_resolution_regridded/elevation_regrid_weights.nc"):
    regridder = xe.Regridder(da, template, "bilinear", weights=STORAGE_DIR+"../elevation/orig_resolution_regridded/elevation_regrid_weights.nc")

da_regridded = regridder(da)
da_regridded.name = "elevation"
da_regridded.attrs["source"] = "NOAA GLOBE (regridded to match heatwave template)"
da_regridded.to_netcdf(STORAGE_DIR+"../elevation/orig_resolution_regridded/elevation_regridded.nc")


#%% regrid to era5
from calc_era5_percentiles import load_era5_t2m
era5 = load_era5_t2m().isel(time=0).to_dataset(name='t2m')
if not os.path.exists(STORAGE_DIR+"../elevation/era_regridded/elevation_to_era5_regrid_weights.nc"):
    regridder_era5 = xe.Regridder(da, era5, "bilinear", reuse_weights=False)
    regridder_era5.to_netcdf(STORAGE_DIR+"../elevation/era_regridded/elevation_to_era5_regrid_weights.nc")
else:
    regridder_era5 = xe.Regridder(da, era5, "bilinear", weights=STORAGE_DIR+"../elevation/era_regridded/elevation_to_era5_regrid_weights.nc")
da_regridded_era5 = regridder_era5(da)
da_regridded_era5.name = "elevation"
da_regridded_era5.attrs["source"] = "NOAA GLOBE (regridded to match ERA5 template)"
da_regridded_era5.to_netcdf(STORAGE_DIR+"../elevation/era_regridded/elevation_regridded.nc")