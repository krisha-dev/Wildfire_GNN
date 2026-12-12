"""Small, fast-to-queue ERA5 chunk: fire season (Apr-Sep) of selected years, 3-hourly, all five variables.
Result: era5_quick_raw.nc  (daily values are computed afterwards; tmax is the max of 3-hourly samples)."""
import argparse, cdsapi
ap = argparse.ArgumentParser()
ap.add_argument("--years", type=int, nargs="+", default=list(range(2016, 2026)))
ap.add_argument("--out", default="era5_quick_raw.nc")
a = ap.parse_args()
cdsapi.Client().retrieve("reanalysis-era5-single-levels", {
    "product_type": ["reanalysis"],
    "variable": ["2m_temperature", "2m_dewpoint_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind", "total_precipitation"],
    "year": [str(y) for y in a.years], "month": [f"{m:02d}" for m in range(4, 10)],
    "day": [f"{d:02d}" for d in range(1, 32)], "time": [f"{h:02d}:00" for h in range(0, 24, 3)],
    "area": [46.0, -2.0, 42.0, 8.0], "data_format": "netcdf", "download_format": "unarchived"}, a.out)
print("done", a.out)
