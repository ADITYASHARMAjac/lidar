"""Point filtering and spatial processing."""

import numpy as np
import logging
from typing import Tuple, Callable
from scipy.spatial import cKDTree

from lidar_crop_analysis.core.data_structures import PointCloud

logger = logging.getLogger(__name__)


class PointFilter:
    """Advanced point filtering operations."""
    
    @staticmethod
    def filter_by_intensity(pcd, min_intensity: float = None, max_intensity: float = None):
        """Filter points by intensity range."""
        if pcd.intensity is None:
            return pcd
        
        mask = np.ones(pcd.n_points, dtype=bool)
        
        if min_intensity is not None:
            mask &= pcd.intensity >= min_intensity
        if max_intensity is not None:
            mask &= pcd.intensity <= max_intensity
        
        return pcd.get_subset(np.where(mask)[0])
    
    @staticmethod
    def filter_by_height(pcd, min_height: float = None, max_height: float = None):
        """Filter points by height range."""
        z = pcd.points[:, 2]
        mask = np.ones(pcd.n_points, dtype=bool)
        
        if min_height is not None:
            mask &= z >= min_height
        if max_height is not None:
            mask &= z <= max_height
        
        return pcd.get_subset(np.where(mask)[0])
    
    @staticmethod
    def filter_by_normal_angle(pcd, angle_threshold: float = 45.0):
        """Filter points based on surface normal angle."""
        if pcd.normals is None:
            return pcd
        
        # Angle to vertical (z-axis)
        z_axis = np.array([0, 0, 1])
        angles = np.arccos(np.abs(np.dot(pcd.normals, z_axis))) * 180 / np.pi
        
        mask = angles < angle_threshold
        return pcd.get_subset(np.where(mask)[0])
    
    @staticmethod
    def filter_by_classification(pcd, classes: list):
        """Filter points by classification label."""
        if pcd.classification is None:
            return pcd
        
        mask = np.isin(pcd.classification, classes)
        return pcd.get_subset(np.where(mask)[0])
    
    @staticmethod
    def custom_filter(pcd, filter_func: Callable) -> 'PointCloud':
        """
        Apply custom filter function.
        
        Args:
            pcd: Point cloud
            filter_func: Function that takes points array and returns boolean mask
            
        Returns:
            Filtered point cloud
        """
        mask = filter_func(pcd.points)
        return pcd.get_subset(np.where(mask)[0])


class SpatialFilter:
    """Spatialfiltering operations."""
    
    @staticmethod
    def crop_to_bounds(pcd, bounds: np.ndarray):
        """Crop point cloud to bounding box."""
        min_bound, max_bound = bounds
        mask = np.all((pcd.points >= min_bound) & (pcd.points <= max_bound), axis=1)
        return pcd.get_subset(np.where(mask)[0])
    
    @staticmethod
    def crop_to_cylinder(pcd, center: np.ndarray, radius: float, z_min: float = None, 
                         z_max: float = None):
        """Crop point cloud to cylindrical region."""
        xy = pcd.points[:, :2]
        center_xy = center[:2]
        
        distances = np.linalg.norm(xy - center_xy, axis=1)
        mask = distances <= radius
        
        if z_min is not None:
            mask &= pcd.points[:, 2] >= z_min
        if z_max is not None:
            mask &= pcd.points[:, 2] <= z_max
        
        return pcd.get_subset(np.where(mask)[0])
    
    @staticmethod
    def crop_to_sphere(pcd, center: np.ndarray, radius: float):
        """Crop point cloud to spherical region."""
        distances = np.linalg.norm(pcd.points - center, axis=1)
        mask = distances <= radius
        return pcd.get_subset(np.where(mask)[0])
    
    @staticmethod
    def remove_duplicates(pcd, tolerance: float = 1e-6):
        """Remove duplicate points."""
        tree = cKDTree(pcd.points)
        
        # Find duplicate groups
        pairs = tree.query_pairs(r=tolerance)
        
        # Mark duplicate points for removal
        duplicates = set()
        for i, j in pairs:
            duplicates.add(j)
        
        mask = np.ones(pcd.n_points, dtype=bool)
        mask[list(duplicates)] = False
        
        return pcd.get_subset(np.where(mask)[0])
    
    @staticmethod
    def extract_region_of_interest(pcd, roi_mask: np.ndarray):
        """Extract region of interest based on mask."""
        return pcd.get_subset(np.where(roi_mask)[0])
