"""Export a chronologically sorted, explicitly named MODIS NDVI stack from Google Earth Engine.

Usage: python scripts/gee_ndvi_export.py --start 2022-03-01 --end 2022-06-05 --project <gcp-project>
Each band is one 16-day MOD13Q1 composite, named NDVI_t00, NDVI_t01, ... in time order, with the
acquisition dates written to a sidecar JSON so the order can be audited.
"""
import argparse
import json

import ee

ap = argparse.ArgumentParser()
ap.add_argument("--start", required=True)
ap.add_argument("--end", required=True)
ap.add_argument("--project", required=True)
ap.add_argument("--bbox", nargs=4, type=float, default=[-2.0, 42.0, 8.0, 46.0], help="W S E N")
ap.add_argument("--name", default="ndvi_stack")
a = ap.parse_args()

ee.Initialize(project=a.project)
region = ee.Geometry.Rectangle(a.bbox)
col = (ee.ImageCollection("MODIS/061/MOD13Q1").filterDate(a.start, a.end).filterBounds(region)
       .select("NDVI").sort("system:time_start"))          # <- the sort that was missing

times = col.aggregate_array("system:time_start").getInfo()
assert times == sorted(times) and len(times) >= 2, "collection is empty or not chronological"
imgs = col.toList(len(times))
stack = ee.Image.cat([ee.Image(imgs.get(i)).multiply(0.0001).rename(f"NDVI_t{i:02d}") for i in range(len(times))])

json.dump({"epoch_ms": times, "bands": [f"NDVI_t{i:02d}" for i in range(len(times))]}, open(f"{a.name}_dates.json", "w"), indent=1)
task = ee.batch.Export.image.toDrive(image=stack.clip(region), description=a.name, region=region, scale=250,
                                     crs="EPSG:4326", maxPixels=1e10, fileFormat="GeoTIFF")
task.start()
print(f"Started export of {len(times)} bands; dates saved to {a.name}_dates.json")
