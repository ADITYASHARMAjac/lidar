"""Data structures for LiDAR point cloud handling."""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List
from datetime import datetime


@dataclass
class PointCloud:
    """
    Core point cloud data structure for LiDAR data.
    
    Attributes:
        points: Nx3 array of (x, y, z) coordinates
        intensity: Optional intensity values
        classification: Optional classification labels
        normals: Optional surface normals
        colors: Optional RGB color values
        metadata: Additional metadata
    """
    points: np.ndarray
    intensity: Optional[np.ndarray] = None
    classification: Optional[np.ndarray] = None
    normals: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None
    metadata: dict = None
    
    def __post_init__(self):
        """Validate data structures."""
        assert self.points.ndim == 2, "Points must be Nx3 array"
        assert self.points.shape[1] == 3, "Points must have 3 coordinates"
        
        n_points = self.points.shape[0]
        
        if self.intensity is not None:
            assert len(self.intensity) == n_points, "Intensity length mismatch"
        if self.classification is not None:
            assert len(self.classification) == n_points, "Classification length mismatch"
        if self.normals is not None:
            assert self.normals.shape == (n_points, 3), "Normals shape mismatch"
        if self.colors is not None:
            assert self.colors.shape[0] == n_points, "Colors count mismatch"
            
        if self.metadata is None:
            self.metadata = {}
    
    @property
    def n_points(self) -> int:
        """Return number of points."""
        return self.points.shape[0]
    
    @property
    def bounds(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return bounding box (min, max)."""
        return self.points.min(axis=0), self.points.max(axis=0)
    
    @property
    def center(self) -> np.ndarray:
        """Return point cloud center."""
        return self.points.mean(axis=0)
    
    def get_subset(self, indices: np.ndarray) -> 'PointCloud':
        """Extract subset of point cloud."""
        subset_data = {
            'points': self.points[indices],
            'intensity': self.intensity[indices] if self.intensity is not None else None,
            'classification': self.classification[indices] if self.classification is not None else None,
            'normals': self.normals[indices] if self.normals is not None else None,
            'colors': self.colors[indices] if self.colors is not None else None,
        }
        return PointCloud(**subset_data)


@dataclass
class CropPatch:
    """
    Represents a single crop region extracted from point cloud.
    
    Attributes:
        point_cloud: PointCloud object for this patch
        crop_id: Unique identifier for the crop
        location: (row, col) grid location
        bounds: Bounding box of the crop
        health_score: Computed health score (0-100)
        canopy_metrics: Dictionary of canopy-related metrics
    """
    point_cloud: PointCloud
    crop_id: str
    location: Tuple[int, int]
    bounds: Tuple[np.ndarray, np.ndarray]
    health_score: Optional[float] = None
    canopy_metrics: dict = None
    
    def __post_init__(self):
        """Initialize default values."""
        if self.canopy_metrics is None:
            self.canopy_metrics = {}
    
    def get_height_range(self) -> Tuple[float, float]:
        """Get min and max height of crop."""
        z = self.point_cloud.points[:, 2]
        return float(z.min()), float(z.max())
    
    def get_volume(self) -> float:
        """Estimate volume of crop canopy."""
        min_bound, max_bound = self.bounds
        volume = np.prod(max_bound - min_bound)
        return float(volume)


@dataclass
class CroppingBoundingBox:
    """
    Georeferenced bounding box for a crop area.
    
    Attributes:
        x_min, x_max, y_min, y_max: Spatial boundaries
        z_min, z_max: Height boundaries
        field_id: Field identifier
        timestamp: Acquisition timestamp
    """
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float
    field_id: Optional[str] = None
    timestamp: Optional[datetime] = None
    
    @property
    def center(self) -> np.ndarray:
        """Return center point."""
        return np.array([
            (self.x_min + self.x_max) / 2,
            (self.y_min + self.y_max) / 2,
            (self.z_min + self.z_max) / 2,
        ])
    
    @property
    def size(self) -> np.ndarray:
        """Return box size in each dimension."""
        return np.array([
            self.x_max - self.x_min,
            self.y_max - self.y_min,
            self.z_max - self.z_min,
        ])
    
    def contains_point(self, point: np.ndarray) -> bool:
        """Check if point is within bounding box."""
        return (self.x_min <= point[0] <= self.x_max and
                self.y_min <= point[1] <= self.y_max and
                self.z_min <= point[2] <= self.z_max)
    
    def to_array(self) -> np.ndarray:
        """Convert to array representation."""
        return np.array([
            [self.x_min, self.y_min, self.z_min],
            [self.x_max, self.y_max, self.z_max]
        ])
