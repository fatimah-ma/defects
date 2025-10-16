# This file makes the defects directory a Python package
"""
Defects analysis package

This package contains modules for analyzing defects in materials.
"""

__version__ = "1.0.0"
__author__ = "Fatimah"

# Import main modules for easier access
try:
    from .defect_analyzer import *
    from .defect_in_gap_detector import *
except ImportError:
    # Fallback for direct script execution
    pass