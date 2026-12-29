"""Build the manuscript, reviewer ZIP and arXiv source archive."""

import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, Path(__file__).with_name("review.py"), "build"], check=True)
