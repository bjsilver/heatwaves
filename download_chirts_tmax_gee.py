"""Export daily CHIRTS Tmax to Drive on its native grid.

Each monthly GeoTIFF contains one band per day, named tmax_YYYYMMDD, in
degrees Celsius. The export covers the Zhang & Zhou South America grid extent.
CHIRTS Daily is available for 1983-2016; the default is the project's
2003-2016 overlap.
"""
#%%
import calendar
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import ee
import xarray as xr

from constants import ZZ_SOURCE_DIR

ee.Authenticate()
ee.Initialize()

DATASET = "UCSB-CHG/CHIRTS/DAILY"
BAND = "maximum_temperature"
START_YEAR = 2003
END_YEAR = 2016
EXPORT_FOLDER = "GEE_Exports"
NODATA = -9999
TARGET_FILE = Path(ZZ_SOURCE_DIR) / "SouthAmerica_Ta_SVCMsp_2003TMAX_daily_tropics30N30S.nc"


def target_extent():
    """Return the outer pixel edges of the existing Zhang & Zhou grid."""
    with xr.open_dataset(TARGET_FILE) as target:
        lon = target.lon
        lat = target.lat
        lon_res = abs((lon[1] - lon[0]).item())
        lat_res = abs((lat[1] - lat[0]).item())
        return [
            lon.min().item() - lon_res / 2,
            lat.min().item() - lat_res / 2,
            lon.max().item() + lon_res / 2,
            lat.max().item() + lat_res / 2,
        ]


def month_dates(year, month):
    days = calendar.monthrange(year, month)[1]
    return [date(year, month, day) for day in range(1, days + 1)]


def export_month(collection, projection, roi, year, month):
    expected_dates = month_dates(year, month)
    start = expected_dates[0]
    end = expected_dates[-1] + timedelta(days=1)
    monthly = collection.filterDate(start.isoformat(), end.isoformat()).sort(
        "system:time_start"
    )
    timestamps = monthly.aggregate_array("system:time_start").getInfo()
    actual_dates = [
        datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc).date()
        for timestamp in timestamps
    ]
    if actual_dates != expected_dates:
        raise ValueError(
            f"{year}-{month:02d}: expected one image for each day; "
            f"found dates {actual_dates}"
        )

    band_names = [f"tmax_{day:%Y%m%d}" for day in expected_dates]
    image = monthly.toBands().rename(band_names).unmask(NODATA, False)
    name = f"chirts_tmax_{year}_{month:02d}"
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=name,
        folder=EXPORT_FOLDER,
        fileNamePrefix=name,
        region=roi,
        crs=projection["crs"],
        crsTransform=projection["transform"],
        fileFormat="GeoTIFF",
        formatOptions={"cloudOptimized": True, "noData": NODATA},
        maxPixels=1e13,
    )
    task.start()
    print(f"{name}: submitted {len(expected_dates)} daily bands (task {task.id})", flush=True)


def main():
    if not 1983 <= START_YEAR <= END_YEAR <= 2016:
        raise ValueError("CHIRTS Daily is available for years 1983-2016.")

    ee.Initialize()
    roi = ee.Geometry.BBox(*target_extent())
    collection = ee.ImageCollection(DATASET).select(BAND)
    projection = ee.Image(collection.first()).projection().getInfo()
    print(f"Native CHIRTS projection: {projection}", flush=True)

    for year in range(START_YEAR, END_YEAR + 1):
        for month in range(1, 13):
            export_month(collection, projection, roi, year, month)

#%%
if __name__ == "__main__":
    main()
