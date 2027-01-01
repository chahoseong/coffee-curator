import subprocess
import sys
from pathlib import Path


def test_installed_coffee_curator_can_be_imported_outside_the_checkout(
    tmp_path: Path,
) -> None:
    # The pytest process has already imported this package during fixture discovery.
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", "import coffee_curator"],
        cwd=tmp_path,
        check=True,
        timeout=15,
    )
