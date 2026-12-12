"""Merge the small ERA5 chunks (era5_quick_N.nc, zip archives with 3-hourly data) into era5_daily.nc.
Daily tmax = max of the 8 samples; d2m/u10/v10 = mean; tp = sum of the 8 sampled hours x3 (rough day total)."""
import glob, zipfile, tempfile, xarray as xr
parts = []
for z in sorted(glob.glob("era5_quick_*.nc")):
    with tempfile.TemporaryDirectory() as tmp:
        zipfile.ZipFile(z).extractall(tmp)
        ds = xr.merge([xr.open_dataset(f).load() for f in sorted(glob.glob(f"{tmp}/*.nc"))])
    ds = ds.drop_vars([v for v in ("number", "expver") if v in ds.coords], errors="ignore")
    r = ds.resample(valid_time="1D")
    parts.append(xr.Dataset({"tmax": r.max()["t2m"], "d2m": r.mean()["d2m"], "u10": r.mean()["u10"],
                             "v10": r.mean()["v10"], "tp": r.sum()["tp"] * 3.0}).rename(valid_time="time"))
out = xr.concat(parts, dim="time").sortby("time")
out = out.sel(time=out.time.dt.month.isin(range(4, 10)))
out.to_netcdf("era5_daily.nc"); print(out)
