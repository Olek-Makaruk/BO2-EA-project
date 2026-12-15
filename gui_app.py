from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lighting_ea.gui import launch_gui


if __name__ == "__main__":
    launch_gui()
