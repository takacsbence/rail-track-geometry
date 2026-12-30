from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.special import fresnel


@dataclass(frozen=True)
class Clothoid:
    """
    Finite clothoid with linearly varying curvature.

    Parameters
    ----------
    start : ndarray, shape (2,)
        Start coordinates [m].
    heading : float
        Initial tangent heading [rad].
    length : float
        Clothoid length [m].
    start_curvature : float
        Initial signed curvature [1/m].
    end_curvature : float
        Final signed curvature [1/m].
    """

    start: NDArray[np.float64]
    heading: float
    length: float
    start_curvature: float
    end_curvature: float

    def __post_init__(self):

        start = np.asarray(self.start, dtype=np.float64)

        if start.shape != (2,):
            raise ValueError("Start must have shape (2,).")

        if not np.all(np.isfinite(start)):
            raise ValueError("Start coordinates must be finite.")

        if not np.isfinite(self.heading):
            raise ValueError("Heading must be finite.")

        if not np.isfinite(self.length) or self.length <= 0.0:
            raise ValueError("Length must be positive and finite.")

        if not np.isfinite(self.start_curvature):
            raise ValueError("Start curvature must be finite.")

        if not np.isfinite(self.end_curvature):
            raise ValueError("End curvature must be finite.")

        object.__setattr__(self, "start", start)

    @property
    def curvature_rate(self) -> float:
        return (
            self.end_curvature - self.start_curvature
        ) / self.length

    def curvature(self, s: float) -> float:
        """
        Signed curvature at local chainage s.
        """

        if not 0.0 <= s <= self.length:
            raise ValueError("Chainage outside clothoid.")

        return (
            self.start_curvature
            + self.curvature_rate * s
        )

    def tangent_heading(self, s: float) -> float:
        """
        Tangent heading at local chainage s.
        """

        if not 0.0 <= s <= self.length:
            raise ValueError("Chainage outside clothoid.")

        return (
            self.heading
            + self.start_curvature * s
            + 0.5 * self.curvature_rate * s**2
        )

    def position(self, s: float) -> NDArray[np.float64]:
        """
        Coordinates at local chainage s.
        """

        if not 0.0 <= s <= self.length:
            raise ValueError("Chainage outside clothoid.")

        if s == 0.0:
            return self.start.copy()

        k0 = self.start_curvature
        a = self.curvature_rate

        if a == 0.0:

            if k0 == 0.0:
                return self.start + s * np.array([
                    np.cos(self.heading),
                    np.sin(self.heading),
                ])

            end_heading = self.heading + k0 * s

            return self.start + np.array([
                (
                    np.sin(end_heading)
                    - np.sin(self.heading)
                ) / k0,
                -(
                    np.cos(end_heading)
                    - np.cos(self.heading)
                ) / k0,
            ])

        sign_a = np.sign(a)

        scale = np.sqrt(abs(a) / np.pi)

        u0 = (
            sign_a * k0
            / np.sqrt(np.pi * abs(a))
        )

        u1 = scale * s + u0

        S0, C0 = fresnel(u0)
        S1, C1 = fresnel(u1)

        delta_C = C1 - C0
        delta_S = S1 - S0

        phase = (
            self.heading
            - k0**2 / (2.0 * a)
        )

        factor = np.sqrt(np.pi / abs(a))

        dx = factor * (
            np.cos(phase) * delta_C
            - sign_a * np.sin(phase) * delta_S
        )

        dy = factor * (
            np.sin(phase) * delta_C
            + sign_a * np.cos(phase) * delta_S
        )

        return self.start + np.array([dx, dy])

    def sample(
        self,
        step: float = 1.0,
    ) -> NDArray[np.float64]:
        """
        Sample clothoid coordinates.

        Useful for plotting and DXF export.
        """

        if not np.isfinite(step) or step <= 0.0:
            raise ValueError("Step must be positive and finite.")

        n = max(
            2,
            int(np.ceil(self.length / step)) + 1,
        )

        chainages = np.linspace(
            0.0,
            self.length,
            n,
        )

        return np.array([
            self.position(float(s))
            for s in chainages
        ])