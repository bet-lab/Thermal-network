"""Regression coverage for beam irradiance on walls and roofs."""

from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

import thermal_network


def surface(tilt, azimuth) -> SimpleNamespace:
    """Describe a surface by its tilt from horizontal and its compass azimuth [deg]."""
    return SimpleNamespace(tilt=tilt, azimuth=azimuth)


def clear_sky_ghi(altitude) -> np.ndarray:
    """Global horizontal irradiance of a clear sky after Haurwitz (1945) [W/m2]."""
    sine = np.sin(np.radians(np.maximum(altitude, 1e-3)))
    return np.where(altitude > 0, 1098 * sine * np.exp(-0.057 / sine), 0.0)


def clear_day(day, dt) -> SimpleNamespace:
    """Build a clear day in Seoul with irradiance that matches the sun position at every step."""
    grid = thermal_network.SimulationTimeParameters(PST=0.0, MST=24.0, dt=dt, start_time=pd.Timestamp(day))
    altitude, azimuth = thermal_network.get_solar_position("서울", grid)
    return SimpleNamespace(sim_time_params=grid, sol_alt=altitude, sol_azi=azimuth, GHI=clear_sky_ghi(altitude))


def hourly_clear_day(day) -> thermal_network.WeatherData:
    """Build the same day the way measured files arrive: hourly sums, interpolated to 60 s."""
    ghi = clear_day(day, 60.0).GHI[1:1441].reshape(24, 60)
    hourly = np.append(0.0, ghi.sum(axis=1) * 60 / 1e6)  # each value is the preceding hour [MJ/m2]
    return thermal_network.WeatherData(
        location="서울",
        sim_time_params=thermal_network.SimulationTimeParameters(
            PST=0.0, MST=24.0, dt=60.0, start_time=pd.Timestamp(day)
        ),
        temperature=np.zeros(26), wind_speed=np.zeros(26), GHI_MJm2=np.append(hourly, 0.0),
    )


class TiltedBeamTest(unittest.TestCase):
    """Beam irradiance must follow the angle between the sun and the surface, at any tilt."""

    DAYS = ("2024-06-21", "2024-12-21")

    # Daily beam [kWh/m2] from pvlib 0.16.2 alone, for the sun path and irradiance of clear_day(day, 300):
    # erbs(ghi, 90 - altitude, day_of_year)["dni"], then beam_component(tilt, azimuth, 90 - altitude, ...).
    PVLIB_DAILY_BEAM = {
        "2024-06-21": {(90, 180): 1.0201, (90, 90): 3.0921, (0, 180): 7.1906, (30, 180): 6.3901, (30, 0): 6.0909},
        "2024-12-21": {(90, 180): 3.9491, (90, 90): 1.0044, (0, 180): 1.8787, (30, 180): 3.6015, (30, 0): 0.0},
    }

    def test_daily_beam_matches_pvlib(self) -> None:
        """Walls and roofs receive pvlib's clear-day beam within 0.5 %."""
        for day, surfaces in self.PVLIB_DAILY_BEAM.items():
            with np.errstate(all="ignore"):
                weather = clear_day(day, 300.0)
            for (tilt, azimuth), expected in surfaces.items():
                with self.subTest(day=day, tilt=tilt, azimuth=azimuth), np.errstate(all="ignore"):
                    beam = thermal_network.get_Norm_BHI(weather, surface(tilt, azimuth))
                    actual = beam[:-1].sum() * 300 / 3.6e6
                    print(f"{day} tilt {tilt:2d} azimuth {azimuth:3d}: {actual:.4f}, pvlib {expected:.4f}", flush=True)
                    self.assertAlmostEqual(actual, expected, delta=max(0.005 * expected, 1e-9))

    def test_beam_is_projection_of_sun_direction_on_surface_normal(self) -> None:
        """For any sun and surface, beam is direct normal irradiance times the cosine of incidence."""
        rng = np.random.default_rng(1222)
        count = 500
        altitude, sun_azimuth = rng.uniform(12.5, 89, count), rng.uniform(0, 360, count)
        weather = SimpleNamespace(
            sol_alt=altitude, sol_azi=sun_azimuth, GHI=rng.uniform(100, 900, count),
            sim_time_params=SimpleNamespace(time_range2=pd.DatetimeIndex(["2024-03-20"] * count)),
        )
        direct_normal = thermal_network.get_BHI_DHI(weather)[0] / np.sin(np.radians(altitude))

        def direction(elevation, azimuth) -> np.ndarray:
            """Unit vector (east, north, up) for an elevation and a compass azimuth [deg]."""
            up, turn = np.radians(elevation), np.radians(azimuth)
            return np.array([np.cos(up) * np.sin(turn), np.cos(up) * np.cos(turn), np.sin(up)])

        for tilt, azimuth in zip(rng.uniform(0, 180, 60), rng.uniform(0, 360, 60)):
            with self.subTest(tilt=tilt, azimuth=azimuth):
                cosine = direction(90 - tilt, azimuth) @ direction(altitude, sun_azimuth)
                np.testing.assert_allclose(
                    thermal_network.get_Norm_BHI(weather, surface(tilt, azimuth)),
                    direct_normal * np.maximum(0, cosine), rtol=1e-9, atol=1e-9,
                )

    def test_flat_roof_receives_all_horizontal_irradiance(self) -> None:
        """A flat roof sees the measured horizontal irradiance, also with the sun low or just set."""
        for day in self.DAYS:
            with self.subTest(day=day), np.errstate(all="ignore"):
                weather = hourly_clear_day(day)
                self.assertGreater(weather.GHI[weather.sol_alt < 0].max(), 1.0)
                np.testing.assert_allclose(
                    thermal_network.solar_to_unit_surface(weather, surface(0, 180)), weather.GHI,
                    rtol=1e-9, atol=1e-9,
                )

    def test_low_sun_beam_is_neither_cut_nor_spiked(self) -> None:
        """Interpolated hourly irradiance must give a plausible, continuous beam near sunrise and sunset.

        522.7 W/m2 is pvlib 0.16.2's largest direct normal irradiance below 12° altitude on these
        days when irradiance and sun position match: erbs(ghi, 90 - altitude, day_of_year)["dni"].
        """
        for day in self.DAYS:
            with np.errstate(all="ignore"):
                weather = hourly_clear_day(day)
            altitude, low = weather.sol_alt, weather.sol_alt < 12
            for azimuth in (60, 90, 120, 240, 270, 300):
                with self.subTest(day=day, azimuth=azimuth), np.errstate(all="ignore"):
                    beam = thermal_network.get_Norm_BHI(weather, surface(90, azimuth))
                    in_front = np.cos(np.radians(weather.sol_azi - azimuth)) > 0.05
                    lit = (altitude > 3) & (weather.GHI > 0) & in_front
                    self.assertTrue(np.isfinite(beam).all())
                    self.assertTrue((beam[lit] > 0).all(), "beam is missing while the sun shines on the wall")
                    self.assertEqual(np.abs(beam[altitude <= 0]).max(), 0.0)
                    self.assertLess(beam[low].max(), 1.2 * 522.7)
                    self.assertLess(np.abs(np.diff(beam)).max(), 40.0, "beam jumps within one minute")

    def test_one_sun_position_serves_several_irradiances(self) -> None:
        """A single altitude and azimuth broadcast over an array of irradiances."""
        weather = SimpleNamespace(
            sol_alt=30.0, sol_azi=180.0, GHI=np.array([200.0, 500.0]),
            sim_time_params=SimpleNamespace(time_range2=pd.DatetimeIndex(["2024-03-20"])),
        )
        beam_horizontal = thermal_network.get_BHI_DHI(weather)[0]
        np.testing.assert_allclose(  # cos 30° / sin 30° on a wall facing the sun
            thermal_network.get_Norm_BHI(weather, surface(90, 180)), beam_horizontal * np.sqrt(3), rtol=1e-12
        )


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.testsRun != 5 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
