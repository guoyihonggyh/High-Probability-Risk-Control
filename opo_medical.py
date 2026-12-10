"""Command-line entry point for the breast cancer policy experiment."""

from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    driver = Path(__file__).resolve().parent / "bandits" / "breast" / "opo_medical.py"
    sys.path.insert(0, str(driver.parent))
    runpy.run_path(str(driver), run_name="__main__")
