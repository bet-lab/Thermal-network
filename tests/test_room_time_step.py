"""Regression coverage for time-step dependence of the coupled room and wall simulation.

The expected values come from closed-form solutions of the room's own heat balance, assembled here
from wall and air properties, and from energy conservation. None of them uses the package's solver.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
from scipy.linalg import expm

import thermal_network


AREAS = (15.0, 15.0, 15.0, 15.0, 25.0, 25.0)  # 5 x 5 x 3 m room [m2]
THICKNESS, CELLS, CONDUCTIVITY, WALL_HEAT = 0.2, 20, 1.6, 2.0e6  # [m], [-], [W/mK], [J/m3K]
H_IN, WIND = 8.0, 2.0  # [W/m2K], [m/s]
H_OUT = 10.79 + 4.192 * WIND  # "medium rough" surface [W/m2K]
AIR_HEAT = 1005 * 1.225 * 75.0  # [J/K]
VENTILATION = AIR_HEAT * 0.5 / 3600  # 0.5 air changes per hour [W/K]
DAY = 86400.0


def run_model(walls, air, dt, outdoor, wind, ghi=None, sun=None) -> dict[str, np.ndarray]:
    """Run one day through the public entry point and return every CSV it writes, keyed by file stem.

    `outdoor` [K] and `wind` [m/s] are functions of time [s]. Without `ghi` and `sun` it stays night.
    """
    grid = thermal_network.SimulationTimeParameters(
        PST=0.0, MST=24.0, dt=dt, start_time=pd.Timestamp("2024-06-21")
    )
    time = np.arange(grid.tN + 1) * dt
    altitude, azimuth = sun(grid) if sun else (np.full(time.size, -10.0), np.zeros(time.size))
    weather = SimpleNamespace(
        sim_time_params=grid, temp=outdoor(time), wind_speed=wind(time),
        GHI=ghi(altitude) if ghi else np.zeros(time.size), sol_alt=altitude, sol_azi=azimuth,
    )
    with TemporaryDirectory() as folder, np.errstate(all="ignore"):
        thermal_network.run_building_exergy_model_fully_unsteady(walls, weather, air, folder)
        return {
            path.stem: pd.read_csv(path, index_col=0).to_numpy() for path in Path(folder).glob("*.csv")
        }


def concrete_room(air_start=20.0) -> tuple[list, thermal_network.IndoorAir]:
    """Build the 75 m3 room with six 20 cm concrete surfaces at 20 °C and air at `air_start` [°C]."""
    walls = [
        thermal_network.Construction(
            f"wall{i}",
            [thermal_network.Layer(THICKNESS, THICKNESS / CELLS, CONDUCTIVITY, 1000.0, 2000.0)],
            "medium rough", 0.6, 20.0, area, 0.0, 90.0,
        )
        for i, area in enumerate(AREAS)
    ]
    return walls, thermal_network.IndoorAir(air_start, 75.0, 0.5, H_IN)


def exact_air_temperature(times, mean, amplitude, phase, air_start) -> np.ndarray:
    """Solve the room exactly in time for outdoor air mean + amplitude * sin(2 pi t / day + phase) [°C].

    The six surfaces are one wall of 110 m2. The state is its 20 cells and the room air, and each
    surface is eliminated as a film and half a cell in series.
    """
    dx, area = THICKNESS / CELLS, sum(AREAS)
    inner = CONDUCTIVITY / dx
    u_out = 1 / (1 / H_OUT + dx / 2 / CONDUCTIVITY)
    u_in = 1 / (1 / H_IN + dx / 2 / CONDUCTIVITY)
    matrix, forcing = np.zeros((CELLS + 1, CELLS + 1)), np.zeros(CELLS + 1)
    for left in range(CELLS - 1):
        matrix[left, left] -= inner
        matrix[left, left + 1] += inner
        matrix[left + 1, left + 1] -= inner
        matrix[left + 1, left] += inner
    matrix[0, 0] -= u_out
    matrix[CELLS - 1, CELLS - 1] -= u_in
    matrix[CELLS - 1, CELLS] += u_in
    matrix[:CELLS] /= WALL_HEAT * dx
    forcing[0] = u_out / (WALL_HEAT * dx)
    matrix[CELLS, CELLS - 1] = area * u_in / AIR_HEAT
    matrix[CELLS, CELLS] = -(area * u_in + VENTILATION) / AIR_HEAT
    forcing[CELLS] = VENTILATION / AIR_HEAT

    omega = 2 * np.pi / DAY
    steady = -np.linalg.solve(matrix, forcing * mean)
    wave = np.linalg.solve(
        1j * omega * np.eye(CELLS + 1) - matrix, forcing * amplitude * np.exp(1j * phase)
    )
    start = np.append(np.full(CELLS, 20.0), air_start) - steady - wave.imag
    return np.array([
        (expm(matrix * t) @ start + steady + (wave * np.exp(1j * omega * t)).imag)[CELLS] for t in times
    ])


class RoomTimeStepTest(unittest.TestCase):
    """The room must follow its exact solution whatever time step the user picks."""

    # Largest allowed error of any hourly air temperature [K]. 3600 s is 35 air time constants (103 s).
    TOLERANCE = {60.0: 0.001, 180.0: 0.002, 240.0: 0.002, 300.0: 0.003, 600.0: 0.01, 1800.0: 0.05, 3600.0: 0.15}

    def check(self, time_steps, mean, amplitude, phase, final_tolerance, air_start=20.0) -> None:
        """Compare hourly air temperatures with the exact solution for each time step."""
        expected = exact_air_temperature(np.arange(25) * 3600.0, mean, amplitude, phase, air_start)
        for dt in time_steps:
            with self.subTest(seconds=dt):
                result = run_model(
                    *concrete_room(air_start), dt,
                    lambda t: 273.15 + mean + amplitude * np.sin(2 * np.pi * t / DAY + phase),
                    lambda t: np.full(t.size, WIND),
                )
                error = result["indoor_air_temperature"][:: round(3600 / dt), 0] - expected
                print(f"dt {dt:6.0f} s: after 24 h {error[-1]:+.5f} K, largest {np.abs(error).max():.5f} K", flush=True)
                self.assertLess(np.abs(error).max(), self.TOLERANCE[dt])
                self.assertLess(abs(error[-1]), final_tolerance)

    def test_cooling_room_follows_exact_solution(self) -> None:
        """A room at 20 °C in constant 0 °C air: explicit air diverges above 207 s here."""
        self.check(self.TOLERANCE, mean=0.0, amplitude=0.0, phase=0.0, final_tolerance=0.002)

    def test_daily_outdoor_swing_follows_exact_solution(self) -> None:
        """Outdoor air swinging 5 ± 8 °C over the day: stale surface temperatures lag this by a step."""
        self.check((300.0, 600.0, 1800.0, 3600.0), mean=5.0, amplitude=8.0, phase=-0.75 * np.pi, final_tolerance=0.02)

    def test_air_warmer_than_walls_follows_exact_solution(self) -> None:
        """Air starting 4 K above everything else: its heat must not be multiplied by a long first step."""
        self.check((60.0, 600.0, 3600.0), mean=20.0, amplitude=0.0, phase=0.0, final_tolerance=0.001, air_start=24.0)


class RoomEnergyBalanceTest(unittest.TestCase):
    """Reported temperatures and heat flows must conserve energy and share one instant."""

    DT = 600.0

    def setUp(self) -> None:
        """Run a layered wall and roof with sun, wind and air that starts 4 K warmer than the walls."""
        insulation = thermal_network.Layer(0.1, 0.02, 0.03, 1500.0, 15.0)
        concrete = thermal_network.Layer(0.2, 0.02, 1.75, 880.0, 2400.0)
        self.walls = [
            thermal_network.Construction("west", [insulation, concrete], "medium rough", 0.5, 20.0, 12.0, 270.0, 90.0),
            thermal_network.Construction("roof", [concrete, insulation], "medium rough", 0.5, 20.0, 20.0, 180.0, 30.0),
        ]
        self.outdoor = lambda t: 293.15 + 6 * np.sin(2 * np.pi * t / DAY - 2)
        self.wind = lambda t: 2 + 1.5 * np.sin(2 * np.pi * t / 20000)
        self.result = run_model(
            self.walls, thermal_network.IndoorAir(24.0, 60.0, 0.5, 7.0), self.DT, self.outdoor, self.wind,
            ghi=lambda altitude: 900 * np.maximum(0, np.sin(np.radians(altitude))),
            sun=lambda grid: thermal_network.get_solar_position("서울", grid),
        )
        self.air = self.result["indoor_air_temperature"][:, 0]
        self.time = np.arange(self.air.size) * self.DT

    def flow_into_wall(self, wall) -> np.ndarray:
        """Heat flow from outdoor air and sun to the outermost cell through the film and half a cell [W/m2]."""
        film = 10.79 + 4.192 * self.wind(self.time)
        half_cell = wall.layers[0].dx / 2 / wall.layers[0].k
        absorbed = self.result[f"{wall.name}_Normal_irradiance"][:, 0]
        outermost = self.result[f"{wall.name}_T"][:, 0]
        return (self.outdoor(self.time) - 273.15 - outermost + absorbed / film) / (half_cell + 1 / film)

    def inward_from_wall(self, wall) -> np.ndarray:
        """Heat flow from the innermost cell to the room air through half a cell and the film [W/m2]."""
        half_cell = wall.layers[-1].dx / 2 / wall.layers[-1].k
        return (self.result[f"{wall.name}_T"][:, -1] - self.air) / (half_cell + 1 / 7.0)

    def test_no_heat_is_lost_or_created(self) -> None:
        """Per step, a wall stores what enters outside minus what the room air receives from it.

        Outdoor flow is averaged over the step; room-side flow is the one saved at its end. The air
        stores that same room-side flow plus ventilation, so both sides of the surface agree.
        """
        ventilation = 1005 * 1.225 * 60.0 * 0.5 / 3600 * (self.outdoor(self.time) - 273.15 - self.air)
        into_air = ventilation[1:].copy()
        for wall in self.walls:
            with self.subTest(wall=wall.name):
                cells = self.result[f"{wall.name}_T"]
                gain = self.flow_into_wall(wall)
                inward = self.inward_from_wall(wall)[1:]
                into_air += wall.area * inward
                capacity = np.concatenate([
                    np.full(round(layer.L / layer.dx), layer.dx * layer.c * layer.rho) for layer in wall.layers
                ])
                stored = np.diff(cells, axis=0) @ capacity
                self.assertGreater(np.ptp(stored), 1e4)
                np.testing.assert_allclose(
                    stored, self.DT * ((gain[1:] + gain[:-1]) / 2 - inward), rtol=0, atol=1e-3
                )
        np.testing.assert_allclose(1005 * 1.225 * 60.0 * np.diff(self.air), self.DT * into_air, rtol=0, atol=1e-3)

    def test_heat_flows_use_temperatures_of_their_own_row(self) -> None:
        """Room heat gain and every cell's flux equal the flows between the temperatures saved beside them."""
        ventilation = 1005 * 1.225 * 60.0 * 0.5 / 3600 * (self.outdoor(self.time) - 273.15 - self.air)
        surfaces = sum(wall.area * self.inward_from_wall(wall) for wall in self.walls)
        np.testing.assert_allclose(self.result["Q_ia"][:, 0], surfaces + ventilation, rtol=0, atol=1e-6)
        for wall in self.walls:
            with self.subTest(wall=wall.name):
                half_cell = np.concatenate([
                    np.full(round(layer.L / layer.dx), layer.dx / 2 / layer.k) for layer in wall.layers
                ])
                between_cells = -np.diff(self.result[f"{wall.name}_T"], axis=1) / (half_cell[:-1] + half_cell[1:])
                flows = np.column_stack((self.flow_into_wall(wall), between_cells, self.inward_from_wall(wall)))
                np.testing.assert_allclose(
                    self.result[f"{wall.name}_q"], (flows[:, :-1] + flows[:, 1:]) / 2, rtol=0, atol=1e-6
                )


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.testsRun != 5 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
