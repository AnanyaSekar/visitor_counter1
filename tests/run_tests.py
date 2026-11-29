"""Test runner that pre-imports native cv2 before pytest discovery."""
import os
import sys
from pathlib import Path

# Add project root to sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import pytest

if __name__ == "__main__":
    sys.exit(pytest.main(["tests"] + sys.argv[1:]))
