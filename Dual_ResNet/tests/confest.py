import os
import sys
from pathlib import Path

# Get the absolute path to the project root directory
project_root = Path(__file__).parent.parent.absolute()

# Add the src directory to Python path
src_path = str(project_root / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

# Also add project root to Python path
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))