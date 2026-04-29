"""LiDAR Crop Analysis - Experiments and Examples"""

# This directory contains example notebooks and scripts
# demonstrating the full functionality of the framework

from .synthetic_data_generator import (
    generate_synthetic_field_data,
    generate_synthetic_diseased_crops
)

__all__ = [
    'generate_synthetic_field_data',
    'generate_synthetic_diseased_crops',
]
