import numpy as np

from dataclasses import dataclass, field
from typing import Literal
from numpy.typing import NDArray
from scipy.special import fresnel
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from src.geometry.line import Line
from src.geometry.circular_arc import CircularArc
from src.geometry.clothoid import Clothoid

ElementType = Literal["line", "arc", "clothoid"]


@dataclass(frozen=True)
class AlignmentElement:
    """
    Horizontal alignment element.

    Parameters
    ----------
    length : float
        Element length [m].
    curvature : float
        Initial signed curvature [1/m].
    end_curvature : float | None
        Final signed curvature [1/m].
        If None, curvature is constant.
    """

    length: float
    curvature: float
    end_curvature: float | None = None

    def __post_init__(self):

        if not np.isfinite(self.length) or self.length <= 0.0:
            raise ValueError("Element length must be positive and finite.")

        if not np.isfinite(self.curvature):
            raise ValueError("Initial curvature must be finite.")

        if (
            self.end_curvature is not None
            and not np.isfinite(self.end_curvature)
        ):
            raise ValueError("Final curvature must be finite.")

    @property
    def kappa_start(self) -> float:
        return self.curvature

    @property
    def kappa_end(self) -> float:
        if self.end_curvature is None:
            return self.curvature

        return self.end_curvature

    @property
    def curvature_rate(self) -> float:
        return (
            self.kappa_end - self.kappa_start
        ) / self.length

    @property
    def element_type(self) -> ElementType:

        if self.kappa_start != self.kappa_end:
            return "clothoid"

        if self.curvature == 0.0:
            return "line"

        return "arc"

    @property
    def radius(self) -> float:
        """
        Initial unsigned radius.
        """

        if self.curvature == 0.0:
            return np.inf

        return 1.0 / abs(self.curvature)

    def curvature_at(self, s: float) -> float:
        """
        Signed curvature at local chainage s.
        """

        if not 0.0 <= s <= self.length:
            raise ValueError("Local chainage outside element.")

        return (
            self.kappa_start
            + self.curvature_rate * s
        )

    def heading_change(self, s: float) -> float:
        """
        Heading change from element start.
        """

        return (
            self.kappa_start * s
            + 0.5 * self.curvature_rate * s**2
        )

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

        Supports straight lines, circular arcs and clothoids.

        The state vector is:
            (easting, northing, heading)

        Position and tangent continuity are guaranteed
        by sequential propagation.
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
                self._propagate_element(
                    e=e,
                    n=n,
                    heading=heading,
                    element=element,
                    local_s=element.length,
                )
            )

            states[i + 1] = (
                end_e,
                end_n,
                end_heading,
            )

        self._states = states

    def _project_clothoid(
            self,
            points: NDArray[np.float64],
            element_index: int,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Fast orthogonal projection onto a finite clothoid.

        Uses:
        - coarse clothoid sampling,
        - cKDTree nearest-neighbour search,
        - Newton refinement,
        - endpoint checks.
        """

        element = self.elements[element_index]

        if element.element_type != "clothoid":
            raise ValueError("Element is not a clothoid.")

        e, n, heading = self._states[element_index]

        length = element.length

        # --------------------------------------------------
        # 1. Sample clothoid
        # --------------------------------------------------

        sample_step = 2.0

        n_samples = max(
            20,
            int(np.ceil(length / sample_step)) + 1,
        )

        sample_s = np.linspace(
            0.0,
            length,
            n_samples,
        )

        sample_points = np.array([
            self._propagate_element(
                e=e,
                n=n,
                heading=heading,
                element=element,
                local_s=float(s),
            )[:2]
            for s in sample_s
        ])

        # --------------------------------------------------
        # 2. KD-tree nearest-neighbour search
        # --------------------------------------------------

        tree = cKDTree(sample_points)

        _, nearest_indices = tree.query(
            points,
            k=1,
        )

        local_s = sample_s[nearest_indices].copy()

        # --------------------------------------------------
        # 3. Newton refinement
        # --------------------------------------------------

        max_iterations = 10
        tolerance = 1e-8

        for _ in range(max_iterations):

            positions = np.array([
                self._propagate_element(
                    e=e,
                    n=n,
                    heading=heading,
                    element=element,
                    local_s=float(s),
                )[:2]
                for s in local_s
            ])

            headings = (
                    heading
                    + element.kappa_start * local_s
                    + 0.5 * element.curvature_rate * local_s ** 2
            )

            tangents = np.column_stack([
                np.cos(headings),
                np.sin(headings),
            ])

            normals = np.column_stack([
                -np.sin(headings),
                np.cos(headings),
            ])

            curvatures = (
                    element.kappa_start
                    + element.curvature_rate * local_s
            )

            residuals = positions - points

            # First derivative of half squared distance
            f1 = np.sum(
                residuals * tangents,
                axis=1,
            )

            # Second derivative of half squared distance
            f2 = (
                    1.0
                    + curvatures
                    * np.sum(
                residuals * normals,
                axis=1,
            )
            )

            # Avoid division by very small values
            safe_f2 = np.where(
                np.abs(f2) > 1e-10,
                f2,
                1.0,
            )

            delta_s = f1 / safe_f2

            new_s = np.clip(
                local_s - delta_s,
                0.0,
                length,
            )

            if np.max(np.abs(new_s - local_s)) < tolerance:
                local_s = new_s
                break

            local_s = new_s

        # --------------------------------------------------
        # 4. Final projected coordinates
        # --------------------------------------------------

        projected = np.array([
            self._propagate_element(
                e=e,
                n=n,
                heading=heading,
                element=element,
                local_s=float(s),
            )[:2]
            for s in local_s
        ])

        # --------------------------------------------------
        # 5. Check endpoints
        # --------------------------------------------------

        start_point = np.array([e, n])

        end_point = self._states[
            element_index + 1, :2
        ]

        d_projected = np.sum(
            (points - projected) ** 2,
            axis=1,
        )

        d_start = np.sum(
            (points - start_point) ** 2,
            axis=1,
        )

        d_end = np.sum(
            (points - end_point) ** 2,
            axis=1,
        )

        use_start = (
                (d_start < d_projected)
                & (d_start <= d_end)
        )

        use_end = (
                (d_end < d_projected)
                & (d_end < d_start)
        )

        local_s[use_start] = 0.0
        projected[use_start] = start_point

        local_s[use_end] = length
        projected[use_end] = end_point

        return local_s, projected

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

            if element.element_type == "clothoid":

                local_s, projected = self._project_clothoid(
                    points=points,
                    element_index=i,
                )

            elif kappa == 0.0:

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
                    + element.kappa_start * local_s
                    + 0.5 * element.curvature_rate * local_s ** 2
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
    def _propagate_element(
        e: float,
        n: float,
        heading: float,
        element: AlignmentElement,
        local_s: float,
    ) -> tuple[float, float, float]:
        """
        Propagate a geometric state through an alignment element.

        Supports:
        - straight lines,
        - circular arcs,
        - clothoids with linearly varying curvature.

        Parameters
        ----------
        e, n : float
            Element start coordinates [m].
        heading : float
            Element start heading [rad].
        element : AlignmentElement
            Alignment element.
        local_s : float
            Distance from element start [m].

        Returns
        -------
        tuple[float, float, float]
            Easting, northing and heading at local_s.
        """

        tolerance = 1e-9 * max(
            1.0,
            element.length,
        )

        if (
                local_s < -tolerance
                or local_s > element.length + tolerance
        ):
            raise ValueError(
                "Local chainage outside alignment element."
            )

        local_s = float(
            np.clip(
                local_s,
                0.0,
                element.length,
            )
        )

        k0 = element.kappa_start
        a = element.curvature_rate

        # Straight or circular element
        if a == 0.0:
            return TrackAlignment._propagate(
                e=e,
                n=n,
                heading=heading,
                length=local_s,
                curvature=k0,
            )

        # Exact start point
        if local_s == 0.0:
            return float(e), float(n), float(heading)

        # Heading change along clothoid
        delta_heading = (
            k0 * local_s
            + 0.5 * a * local_s**2
        )

        end_heading = heading + delta_heading

        # Fresnel integral transformation
        sign_a = np.sign(a)

        scale = np.sqrt(
            abs(a) / np.pi
        )

        u0 = (
            sign_a * k0 / np.sqrt(np.pi * abs(a))
        )

        u1 = (
            scale * local_s + u0
        )

        S0, C0 = fresnel(u0)
        S1, C1 = fresnel(u1)

        delta_C = C1 - C0
        delta_S = S1 - S0

        phase = (
            heading
            - k0**2 / (2.0 * a)
        )

        factor = np.sqrt(
            np.pi / abs(a)
        )

        dx = factor * (
            np.cos(phase) * delta_C
            - sign_a * np.sin(phase) * delta_S
        )

        dy = factor * (
            np.sin(phase) * delta_C
            + sign_a * np.cos(phase) * delta_S
        )

        return (
            float(e + dx),
            float(n + dy),
            float(end_heading),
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

        local_s = np.clip(
            local_s,
            0.0,
            self.elements[index].length,
        )

        return index, float(local_s)

    def position(
            self,
            s: float,
    ) -> NDArray[np.float64]:
        """
        Return EOV coordinates at global chainage s.

        Supports straight lines, circular arcs and clothoids.
        """

        index, local_s = self._locate_element(s)

        element = self.elements[index]

        e, n, heading = self._states[index]

        result_e, result_n, _ = self._propagate_element(
            e=e,
            n=n,
            heading=heading,
            element=element,
            local_s=local_s,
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

        Heading is continuous across element boundaries.
        """

        index, local_s = self._locate_element(s)

        element = self.elements[index]

        start_heading = self._states[index, 2]

        return float(
            start_heading
            + element.heading_change(local_s)
        )

    def curvature(
            self,
            s: float,
    ) -> float:
        """
        Return signed curvature at global chainage s.

        Curvature is constant for lines and circular arcs,
        and varies linearly along clothoids.
        """

        index, local_s = self._locate_element(s)

        element = self.elements[index]

        return float(
            element.curvature_at(local_s)
        )

    def to_geometry(
            self,
    ) -> list[Line | CircularArc | Clothoid]:
        """
        Convert alignment elements into geometric objects.

        Returns
        -------
        list[Line | CircularArc | Clothoid]
            Geometric elements in alignment order.
        """

        geometries = []

        for i, element in enumerate(self.elements):

            e, n, heading = self._states[i]

            if element.element_type == "line":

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

            elif element.element_type == "arc":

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

            elif element.element_type == "clothoid":

                geometry = Clothoid(
                    start=np.array(
                        [e, n],
                        dtype=np.float64,
                    ),
                    heading=float(heading),
                    length=element.length,
                    start_curvature=element.kappa_start,
                    end_curvature=element.kappa_end,
                )

            else:
                raise ValueError(
                    f"Unsupported element type: {element.element_type}"
                )

            geometries.append(geometry)

        return geometries