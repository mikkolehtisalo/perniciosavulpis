"""
conftest.py — pytest configuration for the statistical test suite.

Locates the CLI binary and wordlist relative to the repository root,
then initialises the cli_driver module before any tests run.
"""

import pathlib
import sys
import pytest

# Make this directory importable so test files can `import cli_driver`.
sys.path.insert(0, str(pathlib.Path(__file__).parent))


def _repo_root() -> pathlib.Path:
    """Walk upward from this file until we find the repo root.

    The repo root is identified by having BOTH CMakeLists.txt AND src/
    (to avoid stopping at tests/CMakeLists.txt or other nested files).
    """
    p = pathlib.Path(__file__).resolve().parent
    while p != p.parent:
        if (p / "CMakeLists.txt").exists() and (p / "src").is_dir():
            return p
        p = p.parent
    raise RuntimeError(
        "Cannot locate repo root: no directory with both CMakeLists.txt and src/ "
        "found above " + str(pathlib.Path(__file__).parent)
    )


@pytest.fixture(scope="session", autouse=True)
def setup_cli():
    """Locate CLI binary + wordlist, initialise cli_driver for the whole session."""
    root = _repo_root()
    cli_path = root / "build" / "cli" / "perniciosavulpis-cli"
    wordlist_path = root / "words.txt"

    if not cli_path.exists():
        pytest.fail(
            f"CLI binary not found at {cli_path}.\n"
            "Run 'cmake --build build' (or 'make stat-test') first."
        )
    if not wordlist_path.exists():
        pytest.fail(f"Wordlist not found at {wordlist_path}.")

    import cli_driver
    cli_driver.init(str(cli_path), str(wordlist_path))
