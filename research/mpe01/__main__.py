"""Run MPE-01 from a repository checkout."""

import argparse
import os
from pathlib import Path

from .resources import enforce


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "arithmetic-control", "export", "report"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    enforce()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    if args.command == "run":
        from .experiment import run

        run(args.directory, smoke=args.smoke, adaptive=args.adaptive)
    elif args.command == "arithmetic-control":
        from .arithmetic_control import run

        run(args.directory)
    elif args.command == "export":
        from .export_data import export

        export(args.directory)
    else:
        from .report import report

        report(args.directory)


if __name__ == "__main__":
    main()
