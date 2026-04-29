"""Crop health metrics computation."""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class HealthStatus(Enum):
    """Crop health status classification."""
    EXCELLENT = (90, 100)
    GOOD = (70, 89)
    FAIR = (50, 69)
    POOR = (30, 49)
    CRITICAL = (0, 29)


@dataclass
class HealthIndicator:
    """Individual health indicator."""
    name: str
    value: float
    weight: float
    threshold_min: float = 0.0
    threshold_max: float = 100.0
    description: str = ""


class CropHealthAnalyzer:
    """Comprehensive crop health analysis from LiDAR and related data."""
    
    def __init__(self):
        """Initialize health analyzer."""
        self.indicators: Dict[str, HealthIndicator] = {}
        self._setup_indicators()
    
    def _setup_indicators(self):
        """Setup default health indicators."""
        self.indicators = {
            'height_uniformity': HealthIndicator(
                name='Height Uniformity',
                value=0.0,
                weight=0.15,
                threshold_min=0.0,
                threshold_max=1.0,
                description='Uniformity of plant height across area'
            ),
            'density_score': HealthIndicator(
                name='Canopy Density',
                value=0.0,
                weight=0.20,
                threshold_min=0.0,
                threshold_max=1.0,
                description='Overall point cloud density'
            ),
            'vertical_structure': HealthIndicator(
                name='Vertical Structure',
                value=0.0,
                weight=0.18,
                threshold_min=0.0,
                threshold_max=1.0,
                description='Quality of vertical structure'
            ),
            'intensity_quality': HealthIndicator(
                name='Intensity Quality',
                value=0.0,
                weight=0.15,
                threshold_min=0.0,
                threshold_max=1.0,
                description='Reflection quality (vegetation content)'
            ),
            'leaf_area_index': HealthIndicator(
                name='Leaf Area Index',
                value=0.0,
                weight=0.17,
                threshold_min=0.0,
                threshold_max=10.0,
                description='Estimated leaf area index'
            ),
            'canopy_cover': HealthIndicator(
                name='Canopy Cover',
                value=0.0,
                weight=0.15,
                threshold_min=0.0,
                threshold_max=1.0,
                description='Fraction of ground covered by canopy'
            ),
        }
    
    def compute_health_score(self, canopy_metrics, density_data: Optional[Dict] = None) -> Tuple[float, str]:
        """
        Compute overall crop health score.
        
        Args:
            canopy_metrics: CanopyMetrics object
            density_data: Optional density information
            
        Returns:
            (health_score, status_text)
        """
        # Update indicators from metrics
        self._update_indicators(canopy_metrics, density_data)
        
        # Compute weighted health score
        total_weight = 0.0
        weighted_score = 0.0
        
        for indicator in self.indicators.values():
            # Normalize indicator value to 0-100 range
            normalized_value = self._normalize_indicator(indicator)
            
            weighted_score += normalized_value * indicator.weight
            total_weight += indicator.weight
        
        health_score = weighted_score / total_weight if total_weight > 0 else 0.0
        health_score = np.clip(health_score, 0.0, 100.0)
        
        status = self._get_health_status(health_score)
        
        return health_score, status
    
    def _update_indicators(self, canopy_metrics, density_data: Optional[Dict] = None):
        """Update indicators based on computed metrics."""
        # Height uniformity (normalized from std)
        if canopy_metrics.height_range > 0:
            uniformity = 1.0 - (canopy_metrics.height_std / canopy_metrics.height_range)
            uniformity = np.clip(uniformity, 0.0, 1.0)
        else:
            uniformity = 0.5
        self.indicators['height_uniformity'].value = uniformity * 100
        
        # Density score
        density_score = min(canopy_metrics.point_density / 1000.0, 1.0) * 100
        self.indicators['density_score'].value = density_score
        
        # Vertical structure (based on skewness and kurtosis)
        vertical_structure = self._compute_vertical_structure(canopy_metrics)
        self.indicators['vertical_structure'].value = vertical_structure
        
        # Intensity quality
        if canopy_metrics.intensity_mean is not None:
            intensity_quality = min(canopy_metrics.intensity_mean / 100.0, 1.0) * 100
        else:
            intensity_quality = 50.0
        self.indicators['intensity_quality'].value = intensity_quality
        
        # Leaf Area Index
        lai_score = (canopy_metrics.leaf_area_index / 10.0) * 100
        self.indicators['leaf_area_index'].value = np.clip(lai_score, 0, 100)
        
        # Canopy cover
        self.indicators['canopy_cover'].value = canopy_metrics.canopy_cover_fraction * 100
    
    def _compute_vertical_structure(self, canopy_metrics) -> float:
        """Compute vertical structure quality score."""
        # Good structure has moderate skewness and kurtosis
        # Ideal: height distribution is somewhat normal with slight positive skew
        
        skewness_penalty = abs(canopy_metrics.height_skewness) / 3.0  # Normalize
        kurtosis_penalty = abs(canopy_metrics.height_kurtosis) / 5.0  # Normalize
        
        penalty = min(skewness_penalty + kurtosis_penalty, 2.0)
        score = (1.0 - penalty / 2.0) * 100
        
        return float(np.clip(score, 0, 100))
    
    def _normalize_indicator(self, indicator: HealthIndicator) -> float:
        """Normalize indicator to 0-100 scale."""
        range_val = indicator.threshold_max - indicator.threshold_min
        if range_val == 0:
            return indicator.value
        
        normalized = ((indicator.value - indicator.threshold_min) / range_val) * 100
        return float(np.clip(normalized, 0, 100))
    
    def _get_health_status(self, score: float) -> str:
        """Get health status text from score."""
        for status in HealthStatus:
            min_score, max_score = status.value
            if min_score <= score <= max_score:
                return status.name
        return "UNKNOWN"
    
    def get_detailed_health_report(self, canopy_metrics, 
                                   density_data: Optional[Dict] = None) -> Dict:
        """
        Generate detailed health report.
        
        Args:
            canopy_metrics: CanopyMetrics object
            density_data: Optional density information
            
        Returns:
            Dictionary with detailed report
        """
        health_score, status = self.compute_health_score(canopy_metrics, density_data)
        
        report = {
            'overall_health_score': float(health_score),
            'health_status': status,
            'indicators': {},
            'recommendations': self._generate_recommendations(health_score, canopy_metrics),
            'metrics_summary': canopy_metrics.to_dict() if hasattr(canopy_metrics, 'to_dict') else {},
        }
        
        # Add individual indicators
        for key, indicator in self.indicators.items():
            report['indicators'][key] = {
                'name': indicator.name,
                'value': float(indicator.value),
                'weight': float(indicator.weight),
                'normalized_score': float(self._normalize_indicator(indicator)),
                'description': indicator.description,
            }
        
        return report
    
    def _generate_recommendations(self, health_score: float, canopy_metrics) -> List[str]:
        """Generate recommendations based on health score."""
        recommendations = []
        
        if health_score < 30:
            recommendations.append("CRITICAL: Immediate intervention required")
        elif health_score < 50:
            recommendations.append("Consider irrigation or nutrient supplementation")
        elif health_score < 70:
            recommendations.append("Monitor closely for disease or pest activity")
        else:
            recommendations.append("Healthy condition maintained")
        
        # Specific recommendations
        if canopy_metrics.height_std > canopy_metrics.height_mean * 0.5:
            recommendations.append("High height variability detected - check for disease or damage")
        
        if canopy_metrics.point_density < 10:
            recommendations.append("Low canopy density - may indicate nutrient deficiency")
        
        if canopy_metrics.leaf_area_index < 2:
            recommendations.append("LAI below optimal range - consider promoting leaf development")
        
        return recommendations


# Type hint for health analyzer functions
from typing import List
