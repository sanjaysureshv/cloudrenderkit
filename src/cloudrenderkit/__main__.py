"""Allow running CloudRenderKit with ``python -m cloudrenderkit``."""

from __future__ import annotations

import sys

from cloudrenderkit.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
