"""Civil 3D LandXML 1.2 reader for the existing TrackAlignment model.

Geometric chainage uses consistent arc lengths; Civil 3D stationing uses
exported element lengths. These are intentionally kept separate.
"""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import NDArray

from src.models.alignment import AlignmentElement, TrackAlignment


@dataclass(frozen=True)
class LandXMLAlignment:
    alignment: TrackAlignment
    station_start: float
    name: str
    xml_lengths: NDArray[np.float64]

    @property
    def xml_chainages(self) -> NDArray[np.float64]:
        return np.r_[0.0, np.cumsum(self.xml_lengths)]

    def to_stations(self, chainages: NDArray[np.float64]) -> NDArray[np.float64]:
        """Map geometric chainages to Civil 3D stations, piecewise by element."""
        s = np.asarray(chainages, dtype=float)
        if np.any(~np.isfinite(s)) or np.any(s < -1e-8) or np.any(s > self.alignment.length + 1e-8):
            raise ValueError('Chainage outside alignment')
        s = np.clip(s, 0, self.alignment.length)
        geom = self.alignment.chainages
        idx = np.clip(np.searchsorted(geom, s, side='right') - 1, 0, len(self.xml_lengths)-1)
        fraction = (s - geom[idx]) / np.diff(geom)[idx]
        return self.station_start + self.xml_chainages[idx] + fraction * self.xml_lengths[idx]

    def stations(self, points: NDArray[np.float64]):
        """Return (Civil 3D stations, signed offsets, AlignmentProjection)."""
        projection = self.alignment.project_points(points)
        return self.to_stations(projection.chainages), projection.residuals, projection


def _point(item: ET.Element, tag: str) -> NDArray[np.float64]:
    child = item.find('{*}' + tag)
    if child is None or not child.text:
        raise ValueError(f'Missing {tag}')
    values = list(map(float, child.text.split()))
    if len(values) < 2:
        raise ValueError(f'Invalid {tag}')
    return np.array([values[1], values[0]], dtype=float)  # LandXML N,E -> E,N


def _sign(item: ET.Element) -> int:
    rotation = item.get('rot', '').lower()
    if rotation not in ('ccw', 'cw'):
        raise ValueError(f'Unsupported rotation {rotation!r}')
    return 1 if rotation == 'ccw' else -1


def _kappa(radius: str | None, sign: int) -> float:
    if radius is None:
        raise ValueError('Missing radius')
    if radius.upper() in ('INF', 'INFINITY'):
        return 0.0
    value = float(radius)
    if value <= 0:
        raise ValueError('Radius must be positive')
    return sign / value


def read_landxml(path: str | Path, alignment_name: str | None = None,
                 tolerance: float = 0.005, verbose: bool = True) -> LandXMLAlignment:
    root = ET.parse(path).getroot()
    crs = root.find('{*}CoordinateSystem')
    if crs is not None and crs.get('epsgCode') not in (None, '23700'):
        raise ValueError('Expected EPSG:23700')
    candidates = root.findall('.//{*}Alignments/{*}Alignment')
    if alignment_name is not None:
        candidates = [x for x in candidates if x.get('name') == alignment_name]
    if len(candidates) != 1:
        raise ValueError(f'Expected one alignment, found {len(candidates)}')
    source = candidates[0]
    geometry = source.find('{*}CoordGeom')
    if geometry is None or not len(geometry):
        raise ValueError('Missing CoordGeom')

    elements = []
    xml_lengths = []
    endpoints = []
    start_point = None
    start_heading = None
    previous_end = None
    for i, item in enumerate(geometry):
        kind = item.tag.rsplit('}', 1)[-1]
        if kind not in ('Line', 'Curve', 'Spiral'):
            raise ValueError(f'Unsupported element {kind}')
        start, end = _point(item, 'Start'), _point(item, 'End')
        if previous_end is not None and np.linalg.norm(start-previous_end) > tolerance:
            raise ValueError(f'Gap before element {i+1}')
        xml_length = float(item.attrib['length'])
        length = xml_length
        if start_point is None:
            start_point = start
            if kind == 'Line':
                vector = end-start
                start_heading = float(np.arctan2(vector[1], vector[0]))
            elif kind == 'Curve':
                center = _point(item, 'Center')
                radial = start-center
                start_heading = float(np.arctan2(radial[1], radial[0]) + _sign(item)*np.pi/2)
            else:
                raise ValueError('Spiral-first alignment requires an initial heading')
        if kind == 'Line':
            element = AlignmentElement(length=length, curvature=0.0)
        elif kind == 'Curve':
            sign = _sign(item)
            radius = float(item.attrib['radius'])
            center = _point(item, 'Center')
            a = start-center
            b = end-center
            r0, r1 = np.linalg.norm(a), np.linalg.norm(b)
            if max(abs(r0-radius), abs(r1-radius)) > tolerance:
                raise ValueError(f'Curve {i+1}: center/radius inconsistency')
            signed_angle = np.arctan2(a[0]*b[1]-a[1]*b[0], np.dot(a,b))
            sweep = (signed_angle * sign) % (2*np.pi)
            delta = item.get('delta')
            if delta is not None:
                expected = np.deg2rad(float(delta))
                if abs(sweep-expected) > 1e-5:
                    raise ValueError(f'Curve {i+1}: delta differs from endpoint angle')
            length = float(radius*sweep)
            if verbose and abs(length-xml_length) > tolerance:
                print(f'Curve {i+1}: XML length={xml_length:.6f} m; '
                      f'geometric length={length:.6f} m; difference={length-xml_length:+.6f} m')
            element = AlignmentElement(length=length, curvature=sign/radius)
        else:
            if item.get('spiType', '').lower() != 'clothoid':
                raise ValueError('Only clothoids supported')
            sign = _sign(item)
            element = AlignmentElement(length=length,
                curvature=_kappa(item.get('radiusStart'), sign),
                end_curvature=_kappa(item.get('radiusEnd'), sign))
        elements.append(element)
        xml_lengths.append(xml_length)
        endpoints.append(end)
        previous_end = end

    track = TrackAlignment(float(start_point[0]), float(start_point[1]),
                           start_heading, elements)
    errors = np.linalg.norm(track.states[1:,:2]-np.asarray(endpoints),axis=1)
    if verbose:
        print('\nLandXML geometry validation')
        print('---------------------------')
        for i, error in enumerate(errors):
            print(f'{i+1:2d} {elements[i].element_type:10s} '
                  f'geometric L={elements[i].length:10.6f} m '
                  f'endpoint error={error:.6f} m')
    worst = int(np.argmax(errors))
    if errors[worst] > tolerance:
        raise ValueError(f'Geometry mismatch at element {worst+1}: {errors[worst]:.6f} m')
    expected = source.get('length')
    if expected is not None and abs(sum(xml_lengths)-float(expected)) > tolerance:
        raise ValueError('LandXML stationing lengths do not sum to alignment length')
    return LandXMLAlignment(track, float(source.get('staStart','0')),
                            source.get('name',''), np.asarray(xml_lengths,dtype=float))
