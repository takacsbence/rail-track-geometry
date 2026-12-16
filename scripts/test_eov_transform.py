import pyproj
from pyproj import Transformer
from pyproj.datadir import get_user_data_dir

print("pyproj:", pyproj.__version__)
print("PROJ:", pyproj.proj_version_str)
print("PROJ data:", get_user_data_dir())

transformer = Transformer.from_crs(
    "EPSG:4937",
    "EPSG:10660",
    always_xy=True,
    allow_ballpark=False,
    only_best=True,
)

print()
print("Transformation:")
print(transformer.description)

lon = 19.013432
lat = 47.827720
h = 156.857

e, n, H = transformer.transform(lon, lat, h)

print()
print(f"EOV E: {e:.3f} m")
print(f"EOV N: {n:.3f} m")
print(f"Height: {H:.3f} m")