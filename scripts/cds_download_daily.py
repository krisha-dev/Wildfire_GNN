"""Download daily ERA5 weather for the study area and merge it into one NetCDF (era5_daily.nc).

Needs a free Copernicus CDS account and ~/.cdsapirc (the same setup you used for the monthly wind data).
    pip install cdsapi
    python scripts/cds_download_daily.py --start-year 2001 --end-year 2025 --out era5_daily.nc

UNTESTED against the live service: CDS request fields change from time to time. If a request is rejected, open the
dataset page "ERA5 post-processed daily statistics on single levels" on cds.climate.copernicus.eu, tick the same
choices, click "Show API request", and copy the changed field names into REQUEST below.

Output variables: tmax (daily max 2 m temp), d2m (daily mean dewpoint), u10, v10 (daily mean wind), tp (daily total
precipitation). One request per variable and year keeps each request small; the queue can take a while.
"""
import argparse
from pathlib import Path

import cdsapi
import xarray as xr

DATASET = "derived-era5-single-levels-daily-statistics"
VARS = [("tmax", "2m_temperature", "daily_maximum"),
        ("d2m", "2m_dewpoint_temperature", "daily_mean"),
        ("u10", "10m_u_component_of_wind", "daily_mean"),
        ("v10", "10m_v_component_of_wind", "daily_mean"),
        ("tp", "total_precipitation", "daily_sum")]

ap = argparse.ArgumentParser()
ap.add_argument("--start-year", type=int, default=2001)
ap.add_argument("--end-year", type=int, default=2025)
ap.add_argument("--area", type=float, nargs=4, default=[46.0, -2.0, 42.0, 8.0], help="N W S E")
ap.add_argument("--workdir", default="era5_daily_parts")
ap.add_argument("--out", default="era5_daily.nc")
a = ap.parse_args()

work = Path(a.workdir); work.mkdir(exist_ok=True)
client = cdsapi.Client()
for name, cds_var, stat in VARS:
    for year in range(a.start_year, a.end_year + 1):
        f = work / f"{name}_{year}.nc"
        if f.exists():
            continue
        client.retrieve(DATASET, {
            "product_type": "reanalysis", "variable": [cds_var], "year": str(year),
            "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
            "daily_statistic": stat, "time_zone": "utc+00:00", "frequency": "1_hourly",
            "area": a.area, "data_format": "netcdf", "download_format": "unarchived"}, str(f))

merged = []
for name, _, _ in VARS:
    parts = []
    for year in range(a.start_year, a.end_year + 1):
        ds = xr.open_dataset(work / f"{name}_{year}.nc")
        tdim = "valid_time" if "valid_time" in ds.dims else "time"
        var = [v for v in ds.data_vars if ds[v].ndim == 3][0]
        parts.append(ds[var].rename(name).rename({tdim: "time"}).drop_vars(["number", "expver"], errors="ignore"))
    merged.append(xr.concat(parts, dim="time"))
out = xr.merge(merged)
out.to_netcdf(a.out)
print(out)
