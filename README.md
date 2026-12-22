# Thermal-network

Python modules for building thermal-network modeling: transient layer conduction, indoor air, solar radiation, convection, weather preprocessing and energy/exergy calculations.

## Install

Python **3.12+** is declared in [pyproject.toml](pyproject.toml).

```bash
pip install git+https://github.com/BET-lab/Thermal-network.git
```

For repository development, `uv sync` uses the project metadata and its configured dartwork-mpl Git source.

## Regression and compatibility checks

Run these commands from the repository root. GitHub Actions uses the same commands with uv 0.12.9.

```bash
uv run --no-project --python 3.12 scripts/check.py locked 3.12
uv run --no-project --python 3.12 scripts/check.py candidate 3.12
uv run --no-project --python 3.12 scripts/check.py probe 3.15
```

The first Python argument runs the check script. The last selects the Python under test and
can also be a path to a Python executable. Each command uses a fresh temporary environment
and prints the Python and dependency versions, package consistency check, and the results of
six regression tests:

- [TDMA conduction](tests/test_tdma_equilibrium.py): case counts and maximum absolute errors.
- [Room and wall time steps](tests/test_room_time_step.py): indoor air against exact solutions for
  steps of 60–3600 s, and energy conservation of the saved temperatures and heat flows.
- [Beam on walls and roofs](tests/test_tilted_beam.py): daily totals against pvlib, incidence
  geometry, and low sun with interpolated hourly irradiance.
- [Hourly irradiance](tests/test_hourly_irradiance.py): wall beam from hourly sums against pvlib,
  the time each hourly sum belongs to, and conservation of the measured energy.
- [Station coordinates](tests/test_station_coordinates.py): all 73 stations against the positions
  published by the Korea Meteorological Administration, and solar noon against an almanac example.
- [Exergy flow between materials](tests/test_interface_exergy.py): interface temperatures against
  thermal resistances in series, in steady sun and while a wall cools.

- **Locked CI** checks that `uv.lock` matches the project metadata and installs it. Pull
  requests to `main` run Python 3.12 and 3.14, with 3.13 added for changes outside `README.md`
  and `docs/`. Pushes to `main`, monthly runs and published releases run all three.
- **Stable dependency candidates** run only on manual workflow dispatch on 3.12–3.14.
  They freshly resolve the highest compatible stable dependencies under the project's actual
  constraints, keeping dartwork-mpl at its locked Git source and commit. Check the workflow
  logs or retained artifacts for the resolved versions or failure diagnostics.
- **Python 3.15 lock preflight** runs in the same manual workflow. Install stable
  CPython 3.15 separately for a local run. This exploratory check tests installation of the
  current lock and the same regression, so installation or numerical failures remain visible.
  The locked CI matrix covers Python 3.12–3.14.

Dependabot proposes grouped monthly lockfile updates while keeping dartwork-mpl on its current
Git revision. Review the proposed lock changes and regression results before merging. Review the
Python floor annually against the CPython release lifecycle, dependency availability, and
downstream environments. Evaluate a floor change with locked installs and TDMA runs before
changing `requires-python` and the CI matrix.

## Minimal construction example

This creates a one-layer wall and a timestamped simulation grid without requiring external weather data or starting a heat-transfer solve:

```python
import pandas as pd
from thermal_network.core import Layer, Construction
from thermal_network.weather import SimulationTimeParameters

layer = Layer(L=0.10, dx=0.01, k=1.5, c=1000.0, rho=2000.0)
wall = Construction(
    name="example wall", layers=[layer], roughness="medium rough",
    solar_absorptance=0.6, Tinit=20.0, area=10.0,
    azimuth=180.0, tilt=90.0,
)
time = SimulationTimeParameters(
    PST=1.0, MST=24.0, dt=3600.0,
    start_time=pd.Timestamp("2024-01-01"),
)
print(wall.thick, time.end_time)
```

Layer thickness/cell size are in m, conductivity in W/(m·K), specific heat in J/(kg·K), density in kg/m³ and area in m². `Construction` converts its initial temperature from °C to K. `PST`/`MST` are hours and `dt` is seconds. This example defines a construction and grid; a physical solve additionally needs compatible boundary conditions and weather inputs.

## Modules

| Source | Responsibility |
| --- | --- |
| [core.py](src/thermal_network/core.py) | Unit/data utilities, time interpolation, `IndoorAir`, `Layer`, `Construction`, TDMA conduction and building exergy calculations. |
| [weather.py](src/thermal_network/weather.py) | `SimulationTimeParameters`, hourly weather preprocessing, interpolation and solar-position preparation. |
| [radiation.py](src/thermal_network/radiation.py) | Solar position, extraterrestrial radiation, Erbs diffuse fraction and irradiance on oriented surfaces. |
| [convection.py](src/thermal_network/convection.py) | Roughness-dependent external convection coefficients. |
| [location.py](src/thermal_network/location.py) | Korean location latitude/longitude dictionary in decimal degrees; preserve Korean location keys such as `서울`. |
| [constant.py](src/thermal_network/constant.py) | Physical constants and time/energy/length/pressure conversions. |

`SimulationTimeParameters.start_time` already accepts a `pandas.Timestamp` and builds calendar ranges. It labels the simulation grid; it does not establish arbitrary input-weather sampling or automatic alignment to any annual weather file. `WeatherData` still assumes hourly source values. Inspect the [research notebook](src/thermal_network/test.ipynb) and source signatures for coupled examples; match array lengths, time origin and the selected construction before calling `solar_to_unit_surface`.

## Known development limitations

Weather source intervals remain hourly. `WeatherData` reads each irradiance value as the sum over the hour that ends at its time, as in KMA hourly files, and temperature and wind speed as readings at that time. If a file labels each hour by its start, move its irradiance one position later before passing it. Each hour's mean irradiance is placed in the middle of the hour and interpolated linearly. For time steps that divide an hour this keeps the measured total, but it smooths the curve, so around sunrise and sunset irradiance can be too high for the sun position. Beam irradiance is therefore limited to 1.2 times a clear-sky estimate and the excess is counted as diffuse; for a synthetic clear sky this acts only below about 13° solar altitude. In measured data it also acts higher, when the air is very clear or clouds change within the hour: in a year of Gwangju data up to 33°, removing 1.5 % of the beam. On the three synthetic clear days tested, at 60 s steps, the daily beam on east, south and west walls is within 5 % of pvlib. Walls are solved with Crank–Nicolson, so with long steps and thin cells the outermost cells oscillate after a sudden change of outdoor conditions. In a 20 cm concrete wall with 1 cm cells, a 20 K change leaves cell temperatures up to 2.6 K off after one hour at 3600 s steps and 0.06 K at 600 s. Reduce the step until outer-surface results stop changing. CSV naming/columns and temperature conventions across calculation methods also need care. The existing source does not establish a general current validation envelope, and an example construction is not field validation.
