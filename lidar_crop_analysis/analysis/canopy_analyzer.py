"""Canopy density and structure analysis."""

import numpy as np
import logging
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass
from scipy.stats import skew, kurtosis

logger = logging.getLogger(__name__)


@dataclass
class CanopyMetrics:
    """Computed canopy metrics."""
    height_mean: float
    height_std: float
    height_skewness: float
    height_kurtosis: float
    height_range: float
    volume_estimate: float
    point_density: float
    intensity_mean: Optional[float] = None
    intensity_std: Optional[float] = None
    foliage_area: float = 0.0
    leaf_area_index: float = 0.0
    crown_projection_area: float = 0.0
    canopy_cover_fraction: float = 0.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'height_mean': self.height_mean,
            'height_std': self.height_std,
            'height_skewness': self.height_skewness,
            'height_kurtosis': self.height_kurtosis,
            'height_range': self.height_range,
            'volume_estimate': self.volume_estimate,
            'point_density': self.point_density,
            'intensity_mean': self.intensity_mean,
            'intensity_std': self.intensity_std,
            'foliage_area': self.foliage_area,
            'leaf_area_index': self.leaf_area_index,
            'crown_projection_area': self.crown_projection_area,
            'canopy_cover_fraction': self.canopy_cover_fraction,
        }


class CanopyAnalyzer:
    """Analyze crop canopy structure from LiDAR point cloud."""
    
    def __init__(self, grid_size: float = 0.1, height_bins: int = 50):
        """
        Initialize canopy analyzer.
        
        Args:
            grid_size: Size of grid cells for 2D projection
            height_bins: Number of bins for height distribution
        """
        self.grid_size = grid_size
        self.height_bins = height_bins
    
    def compute_canopy_metrics(self, pcd, bounds: Optional[np.ndarray] = None) -> CanopyMetrics:
        """
        Compute comprehensive canopy metrics.
        
        Args:
            pcd: PointCloud object
            bounds: Optional bounding box
            
        Returns:
            CanopyMetrics object
        """
        points = pcd.points
        
        # Height statistics
        z = points[:, 2]
        height_mean = float(np.mean(z))
        height_std = float(np.std(z))
        height_skewness = float(skew(z))
        height_kurtosis = float(kurtosis(z))
        height_range = float(np.max(z) - np.min(z))
        
        # Volume estimation
        if bounds is not None:
            min_bound, max_bound = bounds
            volume = np.prod(max_bound - min_bound)
        else:
            min_pts = points.min(axis=0)
            max_pts = points.max(axis=0)
            volume = np.prod(max_pts - min_pts)
        
        volume_estimate = float(volume)
        
        # Point density
        n_points = len(points)
        point_density = float(n_points / volume_estimate) if volume_estimate > 0 else 0.0
        
        # Intensity statistics
        intensity_mean = None
        intensity_std = None
        if pcd.intensity is not None:
            intensity_mean = float(np.mean(pcd.intensity))
            intensity_std = float(np.std(pcd.intensity))
        
        # Foliage area estimation
        foliage_area = self._estimate_foliage_area(points)
        
        # Leaf Area Index (LAI) estimation
        leaf_area_index = self._estimate_leaf_area_index(points, height_range)
        
        # Crown projection area
        crown_projection_area = self._estimate_crown_projection_area(points)
        
        # Canopy cover fraction
        canopy_cover_fraction = self._estimate_canopy_cover_fraction(points)
        
        return CanopyMetrics(
            height_mean=height_mean,
            height_std=height_std,
            height_skewness=height_skewness,
            height_kurtosis=height_kurtosis,
            height_range=height_range,
            volume_estimate=volume_estimate,
            point_density=point_density,
            intensity_mean=intensity_mean,
            intensity_std=intensity_std,
            foliage_area=foliage_area,
            leaf_area_index=leaf_area_index,
            crown_projection_area=crown_projection_area,
            canopy_cover_fraction=canopy_cover_fraction,
        )
    
    def _estimate_foliage_area(self, points: np.ndarray) -> float:
        """Estimate foliage area using projection."""
        x, y = points[:, 0], points[:, 1]
        
        # Grid-based approach
        x_bins = int((np.max(x) - np.min(x)) / self.grid_size) + 1
        y_bins = int((np.max(y) - np.min(y)) / self.grid_size) + 1
        
        hist, _, _ = np.histogram2d(x, y, bins=[x_bins, y_bins])
        occupied_cells = np.sum(hist > 0)
        
        foliage_area = occupied_cells * (self.grid_size ** 2)
        return float(foliage_area)
    
    def _estimate_leaf_area_index(self, points: np.ndarray, height_range: float) -> float:
        """Estimate Leaf Area Index (LAI)."""
        z = points[:, 2]
        z_min = np.min(z)
        
        # Normalize heights
        normalized_heights = (z - z_min) / (height_range + 1e-6)
        
        # LAI estimation based on vertical distribution
        lai = 1.0 + 4.0 * np.mean(normalized_heights) * (1.0 + np.std(normalized_heights))
        
        # Clamp to reasonable range
        lai = np.clip(lai, 0.1, 10.0)
        
        return float(lai)
    
    def _estimate_crown_projection_area(self, points: np.ndarray) -> float:
        """Estimate crown projection area."""
        x, y = points[:, 0], points[:, 1]
        
        # Convex hull approach
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(points[:, :2])
            area = float(hull.volume)  # 2D volume is area
            return area
        except Exception as e:
            logger.warning(f"Crown projection area computation failed: {e}")
            # Fallback to bounding box
            x_range = np.max(x) - np.min(x)
            y_range = np.max(y) - np.min(y)
            return float(x_range * y_range)
    
    def _estimate_canopy_cover_fraction(self, points: np.ndarray) -> float:
        """Estimate fraction of canopy cover."""
        z = points[:, 2]
        z_mean = np.mean(z)
        
        # Points above mean height as proxy for canopy cover
        above_mean = np.sum(z > z_mean)
        fraction = above_mean / len(z)
        
        return float(np.clip(fraction, 0.0, 1.0))
    
    def get_height_distribution(self, pcd, n_bins: int = 50) -> Tuple[np.ndarray, np.ndarray]:
        """Get height distribution histogram."""
        z = pcd.points[:, 2]
        counts, bins = np.histogram(z, bins=n_bins)
        bin_centers = (bins[:-1] + bins[1:]) / 2
        return bin_centers, counts
    
    def compute_vertical_profile(self, pcd, n_layers: int = 10) -> Dict:
        """Compute vertical profile of point cloud."""
        z = pcd.points[:, 2]
        z_min, z_max = np.min(z), np.max(z)
        
        layer_edges = np.linspace(z_min, z_max, n_layers + 1)
        profile = []
        
        for i in range(n_layers):
            mask = (z >= layer_edges[i]) & (z < layer_edges[i + 1])
            count = np.sum(mask)
            profile.append({
                'layer': i,
                'height_range': (float(layer_edges[i]), float(layer_edges[i + 1])),
                'point_count': int(count),
                'fraction': float(count / len(z)),
            })
        
        return {'layers': profile, 'total_points': len(z)}
    
    def analyze_canopy_uniformity(self, pcd) -> Dict:
        """Analyze uniformity of canopy."""
        x, y, z = pcd.points[:, 0], pcd.points[:, 1], pcd.points[:, 2]
        
        # Grid-based analysis
        x_bins = int((np.max(x) - np.min(x)) / self.grid_size) + 1
        y_bins = int((np.max(y) - np.min(y)) / self.grid_size) + 1
        
        hist, _, _ = np.histogram2d(x, y, bins=[x_bins, y_bins])
        occupied_counts = hist[hist > 0]
        
        return {
            'grid_mean_points': float(np.mean(occupied_counts)),
            'grid_std_points': float(np.std(occupied_counts)),
            'grid_uniformity': float(1.0 - (np.std(occupied_counts) / np.mean(occupied_counts))),
            'occupied_cells': int(np.sum(hist > 0)),
            'total_cells': int(x_bins * y_bins),
        }
