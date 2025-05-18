import os
from pathlib import Path

if os.name == 'nt':
    COLMAP_BIN = r"C:/Users/Leonardo/Colmap/COLMAP.bat" 
else:
    COLMAP_BIN = "colmap"

DEFAULT_DEPTH = 9
DEFAULT_TRIM = 0.01