"""Regression coverage for stationary conduction through the public TDMA solver."""

import unittest

import numpy as np

import thermal_network


class TDMAEquilibriumTest(unittest.TestCase):
    """Check the public solver at equilibrium and during transient conduction."""

    def test_stationary_profiles(self) -> None:
        """Advance flat and linear profiles using the original validation sweep."""
        rng = np.random.default_rng(1219)
        executed = 0
        max_error = 0.0
        for count in (3, 8, 21):
            slab = thermal_network.Construction(
                "wall",
                [thermal_network.Layer(0.2, 0.2 / count, 1.35, 910, 1950)],
                "smooth", 0.7, 20.0, 1.0, 0.0, 90.0,
            )
            position = (np.arange(count) + 0.5) / count
            for step in (1.0, 60.0, 3600.0):
                boundary_pairs = [(20.0, 20.0), *rng.uniform(-10, 35, (10, 2))]
                for case, (left, right) in enumerate(boundary_pairs):
                    with self.subTest(cells=count, seconds=step, pair=case):
                        expected = left + (right - left) * position
                        executed += 1
                        actual = thermal_network.TDMA(
                            slab, expected.copy(), left, right, step
                        )
                        self.assertEqual(actual.shape, expected.shape)
                        self.assertTrue(np.isfinite(actual).all(), "non-finite TDMA output")
                        max_error = max(max_error, np.max(np.abs(actual - expected)))
                        np.testing.assert_allclose(
                            actual, expected, rtol=1e-12, atol=1e-11, equal_nan=False
                        )

        self.assertEqual(executed, 99)
        print(f"TDMA equilibrium: {executed} cases, max absolute error {max_error:.6e}", flush=True)

    def test_transient_dirichlet_mode(self) -> None:
        """One Crank–Nicolson step must damp a three-cell Dirichlet eigenmode."""
        thickness, dx = 0.2, 0.2 / 3
        conductivity, heat_capacity, density = 1.35, 910, 1950
        boundary, step = 20.0, 3600.0
        slab = thermal_network.Construction(
            "wall",
            [thermal_network.Layer(thickness, dx, conductivity, heat_capacity, density)],
            "smooth", 0.7, boundary, 1.0, 0.0, 90.0,
        )
        # The cell-centered Dirichlet second difference maps this mode to -mode / dx**2.
        mode = np.array([1.0, 2.0, 1.0])
        ratio = conductivity * step / (density * heat_capacity * dx**2)
        expected = boundary + ((1.0 - ratio / 2) / (1.0 + ratio / 2)) * mode
        actual = thermal_network.TDMA(slab, boundary + mode, boundary, boundary, step)

        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(np.isfinite(actual).all(), "non-finite TDMA output")
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-11, equal_nan=False)
        max_error = np.max(np.abs(actual - expected))
        print(f"TDMA transient mode: 1 case, max absolute error {max_error:.6e}", flush=True)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.testsRun != 2 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
