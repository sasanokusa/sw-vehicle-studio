"""Allow running `python -m swstudio`."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
