"""CV-algo launcher: ``python main.py --help``.

Runs straight from a source checkout (no ``pip install -e .`` needed).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from cv_algo.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
