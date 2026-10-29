"""Extraction pipeline package for mathematics exam datasets."""
import sys
from pathlib import Path

# Provide backward-compatibility alias 'pipeline' -> 'Extraction_pipeline'
if 'pipeline' not in sys.modules:
    sys.modules['pipeline'] = sys.modules[__name__]
