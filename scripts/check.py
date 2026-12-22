"""Run the regression tests in a fresh locked, candidate, or Python 3.15 environment."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib


ROOT = Path(__file__).resolve().parents[1]
DARTWORK = "dartwork-mpl"
GIT_URL = "https://github.com/dartwork-repo/dartwork-mpl"
GIT_REV = "258ed7f34b7676acea28404c91060563e1c34456"


def check_git_source() -> None:
    """Reject a changed Git URL or lock revision before resolving or installing."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    sources = project["tool"]["uv"]["sources"]
    if sources.get(DARTWORK) != {"git": GIT_URL}:
        raise SystemExit(f"pyproject.toml must point {DARTWORK} to {GIT_URL}")
    locked = [pkg["source"] for pkg in lock["package"] if pkg["name"] == DARTWORK]
    if locked != [{"git": f"{GIT_URL}#{GIT_REV}"}]:
        raise SystemExit(f"uv.lock must pin {DARTWORK} to {GIT_URL}#{GIT_REV}")


def check_installed_git_source(python: Path, env: dict[str, str]) -> None:
    """Verify the installed distribution's reported Git URL and commit."""
    direct_url = subprocess.check_output(
        [python, "-c", "from importlib.metadata import distribution\n"
         "print(distribution('dartwork-mpl').read_text('direct_url.json') or '{}')"],
        cwd=ROOT, env=env, text=True,
    )
    source = json.loads(direct_url)
    vcs = source.get("vcs_info", {})
    if source.get("url") != GIT_URL or vcs.get("vcs") != "git" or vcs.get("commit_id") != GIT_REV:
        raise SystemExit(f"Installed {DARTWORK} must come from {GIT_URL}@{GIT_REV}; got {source}")
    print(f"Verified installed {DARTWORK} Git source: {GIT_URL}@{GIT_REV}", flush=True)


def main() -> None:
    """Install and test one environment, propagating installation and regression failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("locked", "candidate", "probe"))
    parser.add_argument("python", help="Python version or path to a Python executable")
    args = parser.parse_args()
    check_git_source()

    env = os.environ.copy()
    for name in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    for name in (
        "UV_CONCURRENT_BUILDS", "UV_CONCURRENT_DOWNLOADS", "UV_CONCURRENT_INSTALLS",
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONDONTWRITEBYTECODE",
        "CMAKE_BUILD_PARALLEL_LEVEL", "CARGO_BUILD_JOBS", "MAX_JOBS",
    ):
        env[name] = "1"
    env.update(MAKEFLAGS="-j1", MPLBACKEND="Agg")

    with TemporaryDirectory(prefix="thermal-network-ci-") as work:
        venv = Path(work) / "venv"
        env["UV_PROJECT_ENVIRONMENT"] = str(venv)
        env["MPLCONFIGDIR"] = str(Path(work) / "matplotlib")

        def run(*command: str | Path) -> None:
            """Log each command and stop at its first nonzero exit status."""
            print("+", shlex.join(map(str, command)), flush=True)
            subprocess.run(command, cwd=ROOT, env=env, check=True)

        run("uv", "--version")
        if args.mode == "probe":
            # Require an installed stable 3.15 even if uv's download list offers an RC.
            run("uv", "venv", "--no-python-downloads", "--python", args.python, venv)
        else:
            run("uv", "venv", "--python", args.python, venv)
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run(python, "-VV")

        if args.mode == "probe":
            run(python, "-c", "import sys\n"
                "if sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 15) "
                "or sys.version_info.releaselevel != 'final':\n"
                "    sys.exit('The probe requires stable CPython 3.15')")

        if args.mode == "candidate":
            # Replace the unpinned source while resolving the actual package constraints.
            run("uv", "pip", "install", "--python", python, "--refresh", "--resolution", "highest",
                "--prerelease", "disallow", "--no-sources-package", DARTWORK,
                ".", f"{DARTWORK} @ git+{GIT_URL}@{GIT_REV}")
        else:
            run("uv", "lock", "--check", "--python", python)
            run("uv", "sync", "--locked", "--python", python)
        run("uv", "pip", "freeze", "--python", python)
        check_installed_git_source(python, env)
        run("uv", "pip", "check", "--python", python)
        for test in ("test_tdma_equilibrium.py", "test_room_time_step.py", "test_tilted_beam.py",
                     "test_hourly_irradiance.py", "test_station_coordinates.py", "test_interface_exergy.py"):
            run(python, f"tests/{test}")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)
