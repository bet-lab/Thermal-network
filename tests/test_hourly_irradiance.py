"""Regression coverage for turning hourly irradiance sums into irradiance at each time step.

KMA hourly files give the irradiation of the hour that ends at the time stamp. The expected values
come from pvlib, from irradiance that is linear in time (its hourly means are known exactly), and
from conservation of the measured energy.
"""

import unittest

import numpy as np
import pandas as pd

import thermal_network
from test_tilted_beam import hourly_clear_day, surface


def weather_from(sums, dt, hours, pst=0.0, start="2024-06-21 00:00") -> thermal_network.WeatherData:
    """Build weather for `hours` from hourly sums [MJ/m2], with air and wind that rise by 1 per hour."""
    ramp = np.arange(len(sums), dtype=float)
    return thermal_network.WeatherData(
        location="서울",
        sim_time_params=thermal_network.SimulationTimeParameters(
            PST=pst, MST=hours - pst, dt=dt, start_time=pd.Timestamp(start)
        ),
        temperature=ramp, wind_speed=ramp + 1, GHI_MJm2=np.asarray(sums),
    )


class HourlyIrradianceTest(unittest.TestCase):
    """Irradiance must belong to the hour in which it was measured and keep its energy."""

    # Daily beam [kWh/m2] on walls facing 90, 180 and 270° from pvlib 0.16.2 alone, for the sun path and
    # irradiance of test_tilted_beam.clear_day(day, 300), before that irradiance is summed per hour:
    # erbs(ghi, 90 - altitude, day_of_year)["dni"], then beam_component(90, azimuth, 90 - altitude, ...).
    PVLIB_DAILY_BEAM = {
        "2024-03-20": {90: 2.2214, 180: 3.6093, 270: 2.2214},
        "2024-06-21": {90: 3.0921, 180: 1.0201, 270: 3.0921},
        "2024-12-21": {90: 1.0044, 180: 3.9491, 270: 1.0044},
    }

    def test_walls_receive_the_beam_of_the_irradiance_that_was_summed(self) -> None:
        """Hourly sums of a clear day keep pvlib's daily beam within 5 %, in the morning and the afternoon."""
        for day, walls in self.PVLIB_DAILY_BEAM.items():
            with np.errstate(all="ignore"):
                weather = hourly_clear_day(day)
            for azimuth, expected in walls.items():
                with self.subTest(day=day, azimuth=azimuth), np.errstate(all="ignore"):
                    actual = thermal_network.get_Norm_BHI(weather, surface(90, azimuth))[:1440].sum() * 60 / 3.6e6
                    print(f"{day} azimuth {azimuth:3d}: {actual:.4f}, pvlib {expected:.4f}", flush=True)
                    self.assertAlmostEqual(actual, expected, delta=0.05 * expected)

    def test_linear_irradiance_is_recovered_at_its_own_time(self) -> None:
        """For irradiance 100 + 20 t W/m2, each hour's sum is known exactly and so is every step's value.

        The first value describes the hour before the start. After the middle of the last measured hour
        nothing later is known, so its mean is kept.
        """
        cases = (
            {"dt": 60.0}, {"dt": 420.0}, {"dt": 1800.0}, {"dt": 3600.0},
            {"dt": 600.0, "pst": 5.0}, {"dt": 600.0, "start": "2024-06-21 09:00"},
        )
        sums = (100 + 20 * (np.arange(13) - 0.5)) * 3600 / 1e6
        for case in cases:
            with self.subTest(**case), np.errstate(all="ignore"):
                weather = weather_from(sums, hours=12.0, **case)
                time = np.arange(weather.GHI.size) * case["dt"] / 3600
                self.assertGreaterEqual(time[-1], 12.0)
                np.testing.assert_allclose(weather.GHI, 100 + 20 * np.minimum(time, 11.5), rtol=0, atol=1e-9)

    def test_measured_energy_is_kept_when_steps_divide_the_hour(self) -> None:
        """The irradiance of two unequal days adds up to the measured sums, and dark hours stay dark."""
        day = np.zeros(24)
        day[6:21] = [0.02, 0.3, 0.1, 1.9, 2.4, 0.4, 3.1, 3.2, 0.9, 2.6, 2.1, 1.5, 0.2, 0.3, 0.05]
        sums = np.concatenate((day, 0.4 * day[::-1], [0.0, 0.0]))
        for dt in (60.0, 600.0, 1800.0, 3600.0):
            with self.subTest(dt=dt), np.errstate(all="ignore"):
                irradiance = weather_from(sums, dt, 48.0).GHI
                np.testing.assert_allclose(irradiance.sum() * dt / 1e6, sums.sum(), rtol=1e-12)
                self.assertGreaterEqual(irradiance.min(), 0.0)
                time = np.arange(irradiance.size) * dt / 3600
                # Hours ending at 0-5 h and 21-24 h are dark; light may reach half an hour into them.
                self.assertEqual(irradiance[(time <= 4.5) | ((time >= 20.5) & (time <= 24.0))].max(), 0.0)

    def test_air_temperature_and_wind_stay_at_their_own_hour(self) -> None:
        """Temperature and wind are readings at the time stamp, unlike irradiance, and must not move."""
        with np.errstate(all="ignore"):
            weather = weather_from(np.zeros(13), 600.0, 12.0)
        time = np.arange(weather.temp.size) / 6
        np.testing.assert_allclose(weather.temp - 273.15, np.minimum(time, 12.0), rtol=0, atol=1e-9)
        np.testing.assert_allclose(weather.wind_speed - 1, np.minimum(time, 12.0), rtol=0, atol=1e-9)

    def test_file_shorter_than_the_simulation_is_not_filled_silently(self) -> None:
        """Irradiance ends where temperature ends, so a run on a short file still stops with an error."""
        with np.errstate(all="ignore"):
            weather = weather_from(np.ones(10), 600.0, 24.0)
        self.assertEqual(weather.GHI.size, weather.temp.size)
        self.assertLess(weather.GHI.size, weather.sim_time_params.tN)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.testsRun != 5 or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)
