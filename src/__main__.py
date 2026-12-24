"""Allow `python -m src <subcommand>`."""
import sys

from . import analysis, evaluate, visualize

_DISPATCH = {
    "evaluate": evaluate.main,
    "visualize": visualize.main,
    "analysis": analysis.main,
}


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in _DISPATCH:
        print("usage: python -m src {evaluate|visualize|analysis} [args...]")
        sys.exit(1)
    cmd = sys.argv[1]
    sys.argv = sys.argv[1:]
    _DISPATCH[cmd]()


if __name__ == "__main__":
    main()
