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
and prints the Python and dependency versions, package consistency check, TDMA case counts,
and maximum absolute errors.

- **Locked CI** checks that `uv.lock` matches the project metadata and installs it. Pull
  requests to `main` run Python 3.12 and 3.14, with 3.13 added for changes outside `README.md`
  and `docs/`. Pushes to `main`, weekly runs and published releases run all three.
- **Stable dependency candidates** run weekly and on manual workflow dispatch on 3.12–3.14.
  They freshly resolve the highest compatible stable dependencies under the project's actual
  constraints, keeping dartwork-mpl at its locked Git source and commit. Check the workflow
  logs or retained artifacts for the resolved versions or failure diagnostics.
- **Python 3.15 lock preflight** runs in the same weekly and manual workflow. Install stable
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
| [location.py](src/thermal_network/location.py) | Korean location latitude/longitude dictionary; preserve Korean location keys such as `서울`. |
| [constant.py](src/thermal_network/constant.py) | Physical constants and time/energy/length/pressure conversions. |

`SimulationTimeParameters.start_time` already accepts a `pandas.Timestamp` and builds calendar ranges. It labels the simulation grid; it does not establish arbitrary input-weather sampling or automatic alignment to any annual weather file. `WeatherData` still assumes hourly source values. Inspect the [research notebook](src/thermal_network/test.ipynb) and source signatures for coupled examples; match array lengths, time origin and the selected construction before calling `solar_to_unit_surface`.

## Known development limitations

Weather source intervals remain hourly; linear interpolation can leave direct irradiance near sunrise/sunset that requires further treatment. CSV naming/columns and temperature conventions across calculation methods also need care. The existing source does not establish a general current validation envelope, and an example construction is not field validation.
