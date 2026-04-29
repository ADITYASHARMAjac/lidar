#!/usr/bin/env python
"""
Setup script for LiDAR Crop Analysis package.
Install with: pip install -e .
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text() if readme_file.exists() else ""

setup(
    name="lidar_crop_analysis",
    version="1.0.0",
    description="Research-level LiDAR-based automated crop health and canopy density analysis",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Agricultural AI Research Team",
    author_email="research@crophealth.ai",
    url="https://github.com/example/lidar-crop-analysis",
    license="Apache 2.0",
    
    packages=find_packages(),
    
    python_requires=">=3.8",
    
    install_requires=[
        "numpy>=1.20.0",
        "scipy>=1.7.0",
        "scikit-learn>=1.0.0",
        "pandas>=1.3.0",
        "matplotlib>=3.5.0",
    ],
    
    extras_require={
        "full": [
            "open3d>=0.14.0",
            "laspy>=2.0.0",
            "seaborn>=0.11.0",
            "plotly>=5.0.0",
        ],
        "dev": [
            "pytest>=7.0.0",
            "jupyter>=1.0.0",
            "sphinx>=4.5.0",
        ],
    },
    
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Environment :: Console",
        "Intended Audience :: Science/Research",
        "Intended Audience :: Agriculture",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Agriculture",
        "Topic :: Scientific/Engineering :: GIS",
        "Topic :: Scientific/Engineering :: Image Processing",
    ],
    
    keywords="lidar point-cloud agriculture crop-health canopy density",
    
    entry_points={
        "console_scripts": [
            "lidar-analyze=lidar_crop_analysis.experiments.example_workflow:main",
        ],
    },
    
    include_package_data=True,
    zip_safe=False,
)
