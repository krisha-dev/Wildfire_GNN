"""Download ERA5 weather in two yearly requests and compute DAILY values locally -> era5_daily.nc.

Why two requests per year: Copernicus limits one request's size (cost 121,000). A full year of all five hourly
variables costs 262,800, so it is split by what each variable needs:
  stream A  (hourly)   2 m temperature -> daily MAX (tmax),  total precipitation -> daily SUM (tp)
  stream B  (3-hourly) 2 m dewpoint, 10 m u and v wind -> daily MEAN (d2m, u10, v10)

    python scripts/cds_download_hourly.py --stream A &      # two processes in parallel
    python scripts/cds_download_hourly.py --stream B &
    python scripts/cds_download_hourly.py --merge-only      # once both are finished

Daily values use UTC days. Precipitation is the sum of the 24 hourly accumulations stamped 00:00-23:00 UTC
(shifted by one hour relative to the calendar day; fine for fire-weather features).
"""
import argparse
from pathlib import Path

import cdsapi
import xarray as xr

DATASET = "reanalysis-era5-single-levels"
STREAMS = {
    "A": {"variable": ["2m_temperature", "total_precipitation"], "hours": list(range(24))},
    "B": {"variable": ["2m_dewpoint_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"],
          "hours": list(range(0, 24, 3))},
}

ap = argparse.ArgumentParser()
ap.add_argument("--start-year", type=int, default=2001)
ap.add_argument("--end-year", type=int, default=2025)
ap.add_argument("--area", type=float, nargs=4, default=[46.0, -2.0, 42.0, 8.0], help="N W S E")
ap.add_argument("--stream", choices=["A", "B"], default=None, help="download only this stream (run A and B in parallel)")
ap.add_argument("--merge-only", action="store_true")
ap.add_argument("--workdir", default="era5_hourly_parts")
ap.add_argument("--out", default="era5_daily.nc")
a = ap.parse_args()
years = range(a.start_year, a.end_year + 1)
work = Path(a.workdir); work.mkdir(exist_ok=True)


def part(stream, year):
    return work / f"{stream}_{year}.nc"


if not a.merge_only:
    client = cdsapi.Client()
    for s in ([a.stream] if a.stream else ["A", "B"]):
        for year in years:
            if part(s, year).exists():
                continue
            client.retrieve(DATASET, {
                "product_type": ["reanalysis"], "variable": STREAMS[s]["variable"], "year": [str(year)],
                "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
                "time": [f"{h:02d}:00" for h in STREAMS[s]["hours"]], "area": a.area,
                "data_format": "netcdf", "download_format": "unarchived"}, str(part(s, year)))
    if a.stream:
        print(f"Stream {a.stream} finished. Run with --merge-only when both streams are done.")
        raise SystemExit(0)

missing = [f"{s}_{y}" for s in "AB" for y in years if not part(s, y).exists()]
if missing:
    raise SystemExit(f"Cannot merge yet, {len(missing)} files missing, e.g. {missing[:3]}")


def open_year(path):
    ds = xr.open_dataset(path)
    if "expver" in ds.dims:  # recent ERA5T months can carry two versions; take whichever is present
        ds = ds.mean("expver", skipna=True)
    ds = ds.drop_vars([v for v in ("number", "expver") if v in ds.coords], errors="ignore")
    t = "valid_time" if "valid_time" in ds.dims else "time"
    return ds, t


daily = []
for y in years:
    A, t = open_year(part("A", y))
    B, tb = open_year(part("B", y))
    ra, rb = A.resample({t: "1D"}), B.resample({tb: "1D"}).mean()
    d = xr.Dataset({"tmax": ra.max()["t2m"], "tp": ra.sum()["tp"], "d2m": rb["d2m"], "u10": rb["u10"], "v10": rb["v10"]})
    daily.append(d.rename({t: "time"}) if t != "time" else d)
out = xr.concat(daily, dim="time")
out.to_netcdf(a.out)
print(out)
