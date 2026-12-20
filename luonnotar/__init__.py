"""Luonnotar: Arc A750-specialized inference runtime for Muse Glimmer 1.5 30B INT4.

This package contains the Python front end only. All latency-critical model math is
implemented in the native Luonnotar core (C++20 + SYCL/Level Zero).
"""

__version__ = "0.1.0a0"
