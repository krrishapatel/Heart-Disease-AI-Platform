"""
Tests for setup.py and the demo entry point.

setup.py read README_github.md and requirements_github.txt, neither of which is
in this repo, so install_requires came out empty and pip would install the
package with no dependencies. find_packages() also returned an empty list,
because at the time there was no package directory, only two top-level modules.
"""

import runpy
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

setuptools = pytest.importorskip("setuptools", reason="setuptools not installed")


@pytest.fixture(scope="module")
def setup_kwargs():
    with mock.patch("setuptools.setup") as fake_setup:
        runpy.run_path(str(REPO_ROOT / "setup.py"), run_name="__main__")
    return fake_setup.call_args.kwargs


def test_files_setup_py_reads_exist():
    assert (REPO_ROOT / "README.md").exists()
    assert (REPO_ROOT / "requirements.txt").exists()
    assert not (REPO_ROOT / "README_github.md").exists()
    assert not (REPO_ROOT / "requirements_github.txt").exists()


def test_install_requires_is_populated(setup_kwargs):
    requires = setup_kwargs["install_requires"]

    assert requires, "empty means pip installs no dependencies at all"
    assert any(r.startswith("scikit-learn") for r in requires)
    assert any(r.startswith("pandas") for r in requires)


def test_long_description_is_the_readme(setup_kwargs):
    assert len(setup_kwargs["long_description"]) > 1000


def test_modules_are_declared(setup_kwargs):
    """The heart_disease package plus the two top-level entry modules."""
    assert setup_kwargs["packages"] == ["heart_disease"]
    assert (REPO_ROOT / "heart_disease" / "__init__.py").exists()
    assert set(setup_kwargs["py_modules"]) == {
        "heart_disease_ai_platform",
        "demo_heart_disease",
    }


def test_no_placeholder_metadata(setup_kwargs):
    text = repr(setup_kwargs)

    for placeholder in ("Your Name", "your.email", "yourusername"):
        assert placeholder not in text, placeholder


def test_entry_points_resolve(setup_kwargs):
    """
    A console script pointing at a function that does not exist installs fine
    and fails at run time. heart-disease-test pointed at test_platform:main,
    which is no longer a thing.
    """
    import importlib

    for script in setup_kwargs["entry_points"]["console_scripts"]:
        _, target = script.split("=", 1)
        module_name, function_name = target.strip().split(":")
        module = importlib.import_module(module_name)
        assert callable(getattr(module, function_name)), script


def test_demo_runs_without_a_terminal():
    """
    The demo opened with an input() menu, so piping into it or running it from
    CI died on EOFError before it did anything. --simple skips the menu.
    """
    result = subprocess.run(
        [sys.executable, "demo_heart_disease.py", "--simple"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "Demo completed successfully" in result.stdout
    assert "Error assessing patient" not in result.stdout


def test_platform_exits_non_zero_on_failure(tmp_path):
    """
    heart_disease_ai_platform.py printed "Failed to initialize system" and then
    exited 0, so nothing calling it could tell it had not worked. Running it
    from an empty directory finds no data files.
    """
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "heart_disease_ai_platform.py")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 1
    assert "Failed to initialize system" in result.stdout
