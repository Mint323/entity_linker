"""
Standalone entry point — thin wrapper around the package CLI.

Usage:
    cd cross_linker_skill
    python run.py torvalds --source Github --targets Linkedin X
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from cross_linker_skill.__main__ import main

if __name__ == "__main__":
    main()
