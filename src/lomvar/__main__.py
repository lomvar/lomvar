"""Allow ``python -m lomvar``."""

from __future__ import annotations

import sys

from lomvar.cli import main

if __name__ == "__main__":
    sys.exit(main())
