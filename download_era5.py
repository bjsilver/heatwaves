"""Download ERA5 daily-max or ERA5-Land hourly 2m temperature via CDS API.

The default ``era5`` profile requests daily maximums. The ``era5-land`` profile
downloads the hourly data from the CDS ``reanalysis-era5-land`` dataset in
separate monthly files to keep each request within CDS size limits.

Notes
-----
- The ERA5 daily-statistics request uses `daily_statistic`, `time_zone`, and
  `frequency`; the ERA5-Land request instead selects each hourly `time`.
- Both requests use the current `data_format` / `download_format` keys.
- `AREA_BBOX` in `constants.py` is stored as xarray-style slices; CDS expects
  `[north, west, south, east]`.
"""
#%%
from __future__ import annotations

import argparse
from calendar import monthrange
from pathlib import Path
from typing import Iterable, Sequence

from constants import AREA_BBOX, ERA5_PATH

try:
    import cdsapi  # type: ignore[import-not-found]
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "cdsapi is required for this downloader. Install it in your environment first."
    ) from exc


ERA5_DATASET = "derived-era5-single-levels-daily-statistics"
ERA5_LAND_DATASET = "reanalysis-era5-land"
DEFAULT_DATASET = "era5"

# Use the CDS enum key to avoid ambiguous MARS name matching.
VARIABLE = "2m_temperature"
PRODUCT_TYPE = "reanalysis"
DAILY_STATISTIC = "daily_maximum"
TIME_ZONE = "utc+00:00"
FREQUENCY = "1_hourly"

# Adjust these if you want a different period.
START_YEAR = 2001
END_YEAR = 2020

OUTPUT_DIR = Path(ERA5_PATH)
OUTPUT_TEMPLATES = {
    "era5": "era5_land_t2m_dailymax_{year}.nc",
    "era5-land": "era5_land_t2m_hourly_{year}_{month}.nc",
}

MONTHS = [f"{month:02d}" for month in range(1, 13)]
DAYS = [f"{day:02d}" for day in range(1, 32)]
TIMES = [f"{hour:02d}:00" for hour in range(24)]


def bbox_to_cds_area(bbox: dict[str, float]) -> list[float]:
    """Convert a bounding-box dict to CDS area order.

    Parameters
    ----------
    bbox
        Dictionary with west/east/south/north limits.

    Returns
    -------
    list[float]
        CDS area list in `[north, west, south, east]` order.
    """

    north = bbox['northlimit']
    west = bbox['westlimit']
    south = bbox['southlimit']
    east = bbox['eastlimit']
    return [north, west, south, east]


def build_request(year: int, dataset: str, month: str | None = None) -> dict[str, object]:
    """Build a CDS request for the selected dataset and period."""
    area = bbox_to_cds_area(AREA_BBOX)
    if dataset == "era5":
        return {
            "product_type": PRODUCT_TYPE,
            "variable": VARIABLE,
            "year": str(year),
            "month": MONTHS,
            "day": DAYS,
            "daily_statistic": DAILY_STATISTIC,
            "time_zone": TIME_ZONE,
            "frequency": FREQUENCY,
            "area": area,
        }
    if dataset == "era5-land":
        if month is None:
            raise ValueError("A month is required for ERA5-Land requests.")
        return {
            "variable": [VARIABLE],
            "year": [str(year)],
            "month": [month],
            "day": [f"{day:02d}" for day in range(1, monthrange(year, int(month))[1] + 1)],
            "time": TIMES,
            "area": area,
        }
    raise ValueError(f"Unknown dataset profile {dataset!r}; choose 'era5' or 'era5-land'.")


def target_path(
    year: int,
    dataset: str,
    output_dir: Path = OUTPUT_DIR,
    month: str | None = None,
) -> Path:
    try:
        template = OUTPUT_TEMPLATES[dataset]
    except KeyError as exc:
        raise ValueError(
            f"Unknown dataset profile {dataset!r}; choose 'era5' or 'era5-land'."
        ) from exc
    if dataset == "era5-land" and month is None:
        raise ValueError("A month is required for an ERA5-Land output path.")
    return output_dir / template.format(year=year, month=month)


def iter_years(start_year: int = START_YEAR, end_year: int = END_YEAR) -> Iterable[int]:
    return range(start_year, end_year + 1)


def retrieve_year(
    client: cdsapi.Client,
    year: int,
    overwrite: bool = False,
    dataset: str = DEFAULT_DATASET,
    output_dir: Path = OUTPUT_DIR,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cds_dataset = ERA5_DATASET if dataset == "era5" else ERA5_LAND_DATASET
    months = MONTHS if dataset == "era5-land" else [None]
    output_paths = []
    for month in months:
        output_path = target_path(year, dataset, output_dir, month)
        if output_path.exists() and not overwrite:
            print(f"Skipping existing file: {output_path}")
            output_paths.append(output_path)
            continue

        request = {
            **build_request(year, dataset, month),
            "data_format": "netcdf",
            "download_format": "unarchived",
        }
        period = f"{year}-{month}" if month is not None else str(year)
        print(f"Requesting {period} -> {output_path.name}")
        client.retrieve(cds_dataset, request, str(output_path))
        output_paths.append(output_path)

    return output_paths


def main(
    start_year: int = START_YEAR,
    end_year: int = END_YEAR,
    overwrite: bool = False,
    dataset: str = DEFAULT_DATASET,
    output_dir: Path = OUTPUT_DIR,
) -> None:
    if start_year > end_year:
        raise ValueError("start_year must be less than or equal to end_year.")
    if dataset not in OUTPUT_TEMPLATES:
        raise ValueError(f"Unknown dataset profile {dataset!r}; choose 'era5' or 'era5-land'.")

    cds_dataset = ERA5_DATASET if dataset == "era5" else ERA5_LAND_DATASET
    print(f"Dataset: {cds_dataset} ({dataset})")
    print(f"Variable: {VARIABLE}")
    print(f"Area: {bbox_to_cds_area(AREA_BBOX)}")
    print(f"Output directory: {output_dir}")

    client = cdsapi.Client()
    for year in iter_years(start_year, end_year):
        retrieve_year(client, year, overwrite=overwrite, dataset=dataset, output_dir=output_dir)

    print("Download requests complete.")


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=OUTPUT_TEMPLATES,
        default=DEFAULT_DATASET,
        help="Dataset profile to download (ERA5 daily maximums or ERA5-Land hourly data).",
    )
    parser.add_argument("--start-year", type=int, default=START_YEAR)
    parser.add_argument("--end-year", type=int, default=END_YEAR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true", help="Replace files that already exist.")
    return parser.parse_args(args)


if __name__ == "__main__":
    options = parse_args()
    main(
        start_year=options.start_year,
        end_year=options.end_year,
        overwrite=options.overwrite,
        dataset=options.dataset,
        output_dir=options.output_dir,
    )
