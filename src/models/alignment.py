from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.geometry.line import Line
from src.geometry.circular_arc import CircularArc


ElementType = Literal["line", "arc"]


@dataclass(frozen=True)
class AlignmentElement:
    """
    Horizontal alignment element defined by length and curvature.

    Parameters
    ----------
    length : float
        Element length in meters.
    curvature : float
        Signed curvature in 1/m.
        Positive curvature represents a left turn.
    """

    length: float
    curvature: float

    def __post_init__(self):

        if not np.isfinite(self.length):
            raise ValueError("Element length must be finite.")

        if self.length <= 0.0:
            raise ValueError("Element length must be positive.")

        if not np.isfinite(self.curvature):
            raise ValueError("Element curvature must be finite.")

    @property
    def element_type(self) -> ElementType:
        """Return the geometric element type."""

        if self.curvature == 0.0:
            return "line"

        return "arc"

    @property
    def radius(self) -> float:
        """Return unsigned radius in meters."""

        if self.curvature == 0.0:
            return np.inf

        return 1.0 / abs(self.curvature)

@dataclass
class AlignmentProjection:
    """
    Orthogonal projections of measured points onto an alignment.

    Attributes
    ----------
    chainages : ndarray, shape (N,)
        Global chainages of projected points [m].
    coordinates : ndarray, shape (N, 2)
        Projected EOV coordinates [m].
    residuals : ndarray, shape (N,)
        Signed lateral residuals [m].
    distances : ndarray, shape (N,)
        Euclidean distances to the alignment [m].
    element_indices : ndarray, shape (N,)
        Indices of the closest alignment elements.
    """

    chainages: NDArray[np.float64]
    coordinates: NDArray[np.float64]
    residuals: NDArray[np.float64]
    distances: NDArray[np.float64]
    element_indices: NDArray[np.int32]

@dataclass
class TrackAlignment:
    """
    Continuous horizontal railway alignment.

    The alignment consists of straight and circular elements.

    Position and tangent continuity are guaranteed by
    sequential propagation of the geometric state.
    """

    start_e: float
    start_n: float
    start_heading: float

    elements: list[AlignmentElement]

    _chainages: NDArray[np.float64] = field(
        init=False,
        repr=False,
    )

    _states: NDArray[np.float64] = field(
        init=False,
        repr=False,
    )

    def __post_init__(self):

        parameters = (
            self.start_e,
            self.start_n,
            self.start_heading,
        )

        if not all(np.isfinite(v) for v in parameters):
            raise ValueError(
                "Alignment start parameters must be finite."
            )

        if not self.elements:
            raise ValueError(
                "TrackAlignment requires at least one element."
            )

        self._build_geometry()

    def _build_geometry(self):
        """
        Propagate element start states along the alignment.

        The state vector is (easting, northing, heading).
        """

        lengths = np.array(
            [element.length for element in self.elements],
            dtype=np.float64,
        )

        self._chainages = np.concatenate(
            ([0.0], np.cumsum(lengths))
        )

        states = np.zeros(
            (len(self.elements) + 1, 3),
            dtype=np.float64,
        )

        states[0] = (
            self.start_e,
            self.start_n,
            self.start_heading,
        )

        for i, element in enumerate(self.elements):

            e, n, heading = states[i]

            end_e, end_n, end_heading = (
                self._propagate(
                    e=e,
                    n=n,
                    heading=heading,
                    length=element.length,
                    curvature=element.curvature,
                )
            )

            states[i + 1] = (
                end_e,
                end_n,
                end_heading,
            )

        self._states = states

    def project_points(
            self,
            points: NDArray[np.float64],
    ) -> AlignmentProjection:
        """
        Project measured points onto the finite track alignment.

        Each point is assigned to the closest location among all
        straight and circular alignment elements.

        Parameters
        ----------
        points : ndarray, shape (N, 2)
            Measured EOV coordinates.

        Returns
        -------
        AlignmentProjection
            Closest points, chainages, residuals, and element indices.
        """

        points = np.asarray(points, dtype=np.float64)

        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Points must have shape (N, 2).")

        if not np.all(np.isfinite(points)):
            raise ValueError("Point coordinates must be finite.")

        n_points = len(points)

        best_dist2 = np.full(n_points, np.inf)

        best_chainages = np.zeros(n_points)
        best_coordinates = np.zeros((n_points, 2))
        best_residuals = np.zeros(n_points)
        best_elements = np.zeros(n_points, dtype=np.int32)

        for i, element in enumerate(self.elements):

            start_e, start_n, heading = self._states[i]

            start = np.array(
                [start_e, start_n],
                dtype=np.float64,
            )

            length = element.length
            kappa = element.curvature

            if kappa == 0.0:

                # Straight element
                tangent = np.array([
                    np.cos(heading),
                    np.sin(heading),
                ])

                delta = points - start

                local_s = delta @ tangent

                local_s = np.clip(
                    local_s,
                    0.0,
                    length,
                )

                projected = (
                        start
                        + local_s[:, None] * tangent
                )

            else:

                # Circular element
                radius = 1.0 / abs(kappa)

                center = np.array([
                    start_e - np.sin(heading) / kappa,
                    start_n + np.cos(heading) / kappa,
                ])

                start_angle = np.arctan2(
                    start_n - center[1],
                    start_e - center[0],
                )

                delta = points - center

                point_angles = np.arctan2(
                    delta[:, 1],
                    delta[:, 0],
                )

                sweep = kappa * length

                if kappa > 0.0:

                    angles = np.mod(
                        point_angles - start_angle,
                        2.0 * np.pi,
                    )

                    local_s = angles / kappa

                else:

                    angles = np.mod(
                        start_angle - point_angles,
                        2.0 * np.pi,
                    )

                    local_s = angles / abs(kappa)

                # Candidate radial projections
                valid = local_s <= length

                local_s = np.clip(
                    local_s,
                    0.0,
                    length,
                )

                projected = np.zeros_like(points)

                projected_angle = (
                        start_angle
                        + kappa * local_s
                )

                projected[:, 0] = (
                        center[0]
                        + radius * np.cos(projected_angle)
                )

                projected[:, 1] = (
                        center[1]
                        + radius * np.sin(projected_angle)
                )

                # For points outside the arc angular range,
                # select the closest endpoint.
                invalid = ~valid

                if np.any(invalid):
                    end = self._states[i + 1, :2]

                    d_start2 = np.sum(
                        (points[invalid] - start) ** 2,
                        axis=1,
                    )

                    d_end2 = np.sum(
                        (points[invalid] - end) ** 2,
                        axis=1,
                    )

                    use_end = d_end2 < d_start2

                    local_s[invalid] = np.where(
                        use_end,
                        length,
                        0.0,
                    )

                    projected[invalid] = np.where(
                        use_end[:, None],
                        end,
                        start,
                    )

            # Calculate distances to this element
            residual_vectors = points - projected

            dist2 = np.sum(
                residual_vectors ** 2,
                axis=1,
            )

            # Update closest element
            better = dist2 < best_dist2

            if not np.any(better):
                continue

            local_heading = (
                    heading
                    + kappa * local_s
            )

            normal = np.column_stack([
                -np.sin(local_heading),
                np.cos(local_heading),
            ])

            signed = np.sum(
                residual_vectors * normal,
                axis=1,
            )

            best_dist2[better] = dist2[better]

            best_chainages[better] = (
                    self._chainages[i]
                    + local_s[better]
            )

            best_coordinates[better] = projected[better]

            best_residuals[better] = signed[better]

            best_elements[better] = i

        return AlignmentProjection(
            chainages=best_chainages,
            coordinates=best_coordinates,
            residuals=best_residuals,
            distances=np.sqrt(best_dist2),
            element_indices=best_elements,
        )
    
    @staticmethod
    def _propagate(
        e: float,
        n: float,
        heading: float,
        length: float,
        curvature: float,
    ) -> tuple[float, float, float]:
        """
        Propagate a geometric state through a constant-curvature
        element.
        """

        if curvature == 0.0:

            end_e = e + length * np.cos(heading)
            end_n = n + length * np.sin(heading)

            return (
                float(end_e),
                float(end_n),
                float(heading),
            )

        end_heading = heading + curvature * length

        end_e = e + (
            np.sin(end_heading) - np.sin(heading)
        ) / curvature

        end_n = n - (
            np.cos(end_heading) - np.cos(heading)
        ) / curvature

        return (
            float(end_e),
            float(end_n),
            float(end_heading),
        )

    @property
    def length(self) -> float:
        """Return total alignment length in meters."""

        return float(self._chainages[-1])

    @property
    def element_count(self) -> int:
        """Return number of geometric elements."""

        return len(self.elements)

    @property
    def chainages(self) -> NDArray[np.float64]:
        """
        Return cumulative element boundaries in meters.
        """

        return self._chainages.copy()

    @property
    def states(self) -> NDArray[np.float64]:
        """
        Return geometric states at element boundaries.

        Shape: (element_count + 1, 3)
        Columns: easting, northing, heading.
        """

        return self._states.copy()

    def _locate_element(
        self,
        s: float,
    ) -> tuple[int, float]:
        """
        Find the element containing global chainage s.

        Returns
        -------
        index : int
            Element index.
        local_s : float
            Local chainage within the element.
        """

        if not 0.0 <= s <= self.length:
            raise ValueError(
                "Chainage outside alignment."
            )

        index = int(
            np.searchsorted(
                self._chainages,
                s,
                side="right",
            ) - 1
        )

        index = min(
            index,
            self.element_count - 1,
        )

        local_s = s - self._chainages[index]

        return index, float(local_s)

    def position(
        self,
        s: float,
    ) -> NDArray[np.float64]:
        """
        Return EOV coordinates at global chainage s.
        """

        index, local_s = self._locate_element(s)

        element = self.elements[index]

        e, n, heading = self._states[index]

        result_e, result_n, _ = self._propagate(
            e=e,
            n=n,
            heading=heading,
            length=local_s,
            curvature=element.curvature,
        )

        return np.array(
            [result_e, result_n],
            dtype=np.float64,
        )

    def heading(
        self,
        s: float,
    ) -> float:
        """
        Return tangent heading at global chainage s.
        """

        index, local_s = self._locate_element(s)

        element = self.elements[index]

        start_heading = self._states[index, 2]

        return float(
            start_heading
            + element.curvature * local_s
        )

    def curvature(
        self,
        s: float,
    ) -> float:
        """
        Return signed curvature at global chainage s.
        """

        index, _ = self._locate_element(s)

        return self.elements[index].curvature

    def to_geometry(
        self,
    ) -> list[Line | CircularArc]:
        """
        Convert alignment elements into geometric objects.

        Returns
        -------
        list[Line | CircularArc]
            Geometric elements in alignment order.
        """

        geometries = []

        for i, element in enumerate(self.elements):

            e, n, heading = self._states[i]

            if element.curvature == 0.0:

                geometry = Line(
                    point=np.array(
                        [e, n],
                        dtype=np.float64,
                    ),
                    direction=np.array(
                        [
                            np.cos(heading),
                            np.sin(heading),
                        ],
                        dtype=np.float64,
                    ),
                )

            else:

                kappa = element.curvature

                radius = 1.0 / abs(kappa)

                center = np.array(
                    [
                        e - np.sin(heading) / kappa,
                        n + np.cos(heading) / kappa,
                    ],
                    dtype=np.float64,
                )

                start_angle = (
                    heading
                    - np.sign(kappa) * np.pi / 2.0
                )

                sweep_angle = kappa * element.length

                geometry = CircularArc(
                    center=center,
                    radius=radius,
                    start_angle=float(start_angle),
                    sweep_angle=float(sweep_angle),
                )

            geometries.append(geometry)

        return geometries