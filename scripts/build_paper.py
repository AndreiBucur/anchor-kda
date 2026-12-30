"""Build the manuscript, reviewer ZIP and arXiv source archive."""

import argparse
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    subprocess.run([sys.executable, Path(__file__).with_name("review.py"), "build"], check=True)


if __name__ == "__main__":
    main()
