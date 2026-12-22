"""Regression coverage for the temperature, and so the exergy flow, where two materials meet.

The expected values come from thermal resistances in series and from the rule that the heat leaving
one cell enters the next. CXf, the exergy flow at each cell surface, is the only saved result that
uses these interface temperatures.
"""

import unittest

import numpy as np

import thermal_network
from test_room_time_step import run_model


# Thickness [m], cell size [m], conductivity [W/mK]
CONCRETE, INSULATION, BOARD = (0.2, 0.02, 1.75), (0.1, 0.02, 0.03), (0.03, 0.01, 0.16)
WALLS = {
    "insulated outside": (INSULATION, CONCRETE, BOARD),
    "insulated inside": (CONCRETE, INSULATION, BOARD),
    "unequal cells, one material": ((0.1, 0.02, 1.75), (0.05, 0.005, 1.75)),
}
AREA, H_IN, WIND, OUTDOOR = 12.0, 7.0, 2.0, 293.15


def wall_of(layers, capacity) -> thermal_network.Construction:
    """Build a south wall at 20 °C whose layers all store `capacity` [J/m3K]."""
    return thermal_network.Construction(
        "wall", [thermal_network.Layer(*layer, 1000.0, capacity / 1000) for layer in layers],
        "medium rough", 0.5, 20.0, AREA, 180.0, 90.0,
    )


def half_cells(layers) -> np.ndarray:
    """Thermal resistance of half of each cell, from outside to inside [m2K/W]."""
    return np.concatenate([np.full(round(L / dx), dx / 2 / k) for L, dx, k in layers])


class InterfaceExergyTest(unittest.TestCase):
    """Exergy flow between cells must use the temperature that the heat flow implies there."""

    def test_steady_exergy_flow_matches_resistances_in_series(self) -> None:
        """In constant sun, heat runs steadily through film, wall, film and ventilation."""
        for name, layers in WALLS.items():
            with self.subTest(wall=name):
                result = run_model(
                    [wall_of(layers, capacity=2.0e3)], thermal_network.IndoorAir(20.0, 60.0, 0.5, H_IN), 60.0,
                    lambda t: np.full(t.size, OUTDOOR), lambda t: np.full(t.size, WIND),
                    ghi=lambda altitude: np.full(altitude.size, 700.0),
                    sun=lambda grid: (np.full(grid.tN + 1, 40.0), np.full(grid.tN + 1, 180.0)),
                )
                absorbed = result["wall_Normal_irradiance"][-1, 0]
                film = 1 / (10.79 + 4.192 * WIND)
                ventilation = AREA / (1005 * 1.225 * 60.0 * 0.5 / 3600)
                cells = 2 * half_cells(layers)
                flow = absorbed * film / (film + cells.sum() + 1 / H_IN + ventilation)
                surfaces = OUTDOOR + absorbed * film - flow * (film + np.append(0.0, np.cumsum(cells)))
                self.assertGreater(np.ptp(surfaces), 1.0)
                np.testing.assert_allclose(
                    result["wall_CXf"][-2], flow * (1 - OUTDOOR / surfaces), rtol=1e-6, err_msg="CXf [W/m2]"
                )

    def test_heat_leaving_one_cell_enters_the_next_while_the_wall_cools(self) -> None:
        """In changing weather, the saved cell temperatures fix every interface temperature and flow."""
        outdoor = lambda t: 275.0 + 6 * np.sin(2 * np.pi * t / 86400)
        for name, layers in WALLS.items():
            with self.subTest(wall=name):
                result = run_model(
                    [wall_of(layers, capacity=2.0e6)], thermal_network.IndoorAir(20.0, 60.0, 0.5, H_IN), 600.0,
                    outdoor, lambda t: np.full(t.size, WIND),
                )
                cells, half = result["wall_T"] + 273.15, half_cells(layers)
                flow = (cells[:, :-1] - cells[:, 1:]) / (half[:-1] + half[1:])
                between = cells[:, :-1] - flow * half[:-1]
                air = outdoor(np.arange(len(cells)) * 600.0)[:, None]
                # CXf combines step means of the outdoor air, the interface temperature and the flow.
                mean = lambda values: (values[1:] + values[:-1]) / 2
                np.testing.assert_allclose(
                    result["wall_CXf"][:-1, 1:-1], mean(flow) * (1 - mean(air) / mean(between)),
                    rtol=0, atol=1e-8, err_msg="CXf [W/m2]",
                )


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.testsRun != 2 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
