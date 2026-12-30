"""Inspect a LandXML design alignment using the project's TrackAlignment."""
from pathlib import Path
import numpy as np

from src.io.landxml_reader import read_landxml

DATA_FILE = (
    Path(__file__).resolve().parents[1]
    / "data" / "plans" / "tervezett_tengely.xml"
)


def main():
    design = read_landxml(DATA_FILE)
    alignment = design.alignment

    print("Loaded LandXML alignment")
    print("------------------------")
    print(f"File:             {DATA_FILE.name}")
    print(f"Name:             {design.name}")
    print(f"Start station:    {design.station_start:.3f} m")
    end_station = design.to_stations(np.array([alignment.length]))[0]
    print(f"End station: {end_station:.3f} m")
    print(f"Total length:     {alignment.length:.3f} m")
    print(f"Element count:    {alignment.element_count}")
    print(f"Start EOV (Y,X):  {alignment.start_e:.3f}, {alignment.start_n:.3f} m")
    print(f"Start heading:    {np.degrees(alignment.start_heading):.6f} deg (from E axis)")
    end = alignment.position(alignment.length)
    print(f"End EOV (Y,X):    {end[0]:.3f}, {end[1]:.3f} m")

    print("\nElement statistics")
    print("------------------")
    kinds = [element.element_type for element in alignment.elements]
    for kind in ("line", "arc", "clothoid"):
        indices = [i for i, k in enumerate(kinds) if k == kind]
        total = sum(alignment.elements[i].length for i in indices)
        print(f"{kind:10s}: {len(indices):2d} elements, {total:9.3f} m")

    print("\nGeometry elements")
    print("-----------------")
    print(f"{'#':>2} {'Type':<9} {'Start sta.':>12} {'End sta.':>12} "
          f"{'Length':>10} {'k start':>12} {'k end':>12} {'R start':>10}")
    stations = design.to_stations(alignment.chainages)
    for i, element in enumerate(alignment.elements):
        s0 = stations[i]
        s1 = stations[i + 1]
        radius = "inf" if element.kappa_start == 0 else f"{1 / abs(element.kappa_start):.3f}"
        print(f"{i+1:2d} {element.element_type:<9} {s0:12.3f} {s1:12.3f} "
              f"{element.length:10.3f} {element.kappa_start:+12.6f} "
              f"{element.kappa_end:+12.6f} {radius:>10}")

    print("\nContinuity at element boundaries")
    print("--------------------------------")
    states = alignment.states
    print(f"Propagated states: {len(states)}")
    for i in range(1, alignment.element_count):
        left, right = alignment.elements[i-1], alignment.elements[i]
        jump = right.kappa_start - left.kappa_end
        if abs(jump) > 1e-10:
            station = stations[i]
            print(f"Curvature jump at {station:.3f} m: {jump:+.8f} 1/m")
    print("Position and heading are continuous by TrackAlignment construction.")


if __name__ == "__main__":
    main()
