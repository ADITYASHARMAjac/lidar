"""Spectral analysis from LiDAR intensity and reflectance."""

import numpy as np
import logging
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class SpectralAnalyzer:
    """Analyze spectral properties from LiDAR intensity data."""
    
    @staticmethod
    def analyze_intensity_distribution(pcd) -> Dict:
        """Analyze intensity distribution."""
        if pcd.intensity is None:
            return {}
        
        intensity = pcd.intensity
        
        # Percentile-based analysis
        percentiles = [10, 25, 50, 75, 90]
        perc_values = np.percentile(intensity, percentiles)
        
        return {
            'mean': float(np.mean(intensity)),
            'std': float(np.std(intensity)),
            'min': float(np.min(intensity)),
            'max': float(np.max(intensity)),
            'median': float(np.median(intensity)),
            'percentiles': {p: float(v) for p, v in zip(percentiles, perc_values)},
            'skewness': float(np.mean((intensity - np.mean(intensity))**3) / (np.std(intensity)**3)),
            'kurtosis': float(np.mean((intensity - np.mean(intensity))**4) / (np.std(intensity)**4)),
        }
    
    @staticmethod
    def classify_vegetation_health(pcd) -> Dict:
        """Classify vegetation health from spectral data."""
        if pcd.intensity is None:
            return {'classification': 'unknown', 'confidence': 0.0}
        
        intensity = pcd.intensity
        mean_intensity = np.mean(intensity)
        std_intensity = np.std(intensity)
        
        # Healthy vegetation typically has high but variable reflectance
        coefficient_of_variation = std_intensity / (mean_intensity + 1e-6)
        
        if mean_intensity < 50:
            classification = 'shadow_or_water'
        elif mean_intensity < 100:
            classification = 'stressed_vegetation'
        elif coefficient_of_variation > 0.5:
            classification = 'healthy_vegetation'
        else:
            classification = 'moderate_vegetation'
        
        confidence = min(abs(coefficient_of_variation) / 2.0, 1.0)
        
        return {
            'classification': classification,
            'confidence': float(confidence),
            'intensity_score': float(mean_intensity),
            'variability': float(coefficient_of_variation),
        }
    
    @staticmethod
    def compute_vegetation_index(pcd) -> Optional[float]:
        """
        Compute vegetation index from intensity.
        Similar to NDVI but from LiDAR intensity.
        """
        if pcd.intensity is None:
            return None
        
        intensity = pcd.intensity
        mean_int = np.mean(intensity)
        std_int = np.std(intensity)
        
        # Vegetation Index = (std - mean) / (std + mean)
        # Accounts for high variability in healthy vegetation
        vi = (std_int - mean_int) / (std_int + mean_int + 1e-6)
        
        return float(vi)
