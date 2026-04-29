"""Main LiDAR point cloud processor."""

import numpy as np
import logging
from typing import Tuple, Optional, List
from scipy import stats
from sklearn.preprocessing import StandardScaler
from .data_structures import PointCloud

logger = logging.getLogger(__name__)


class PointCloudProcessor:
    """Basic point cloud processing operations."""
    
    @staticmethod
    def normalize_coordinates(pcd: PointCloud) -> PointCloud:
        """Normalize point cloud coordinates to [-1, 1] range."""
        center = pcd.center
        points = pcd.points - center
        
        scale = np.max(np.abs(points))
        if scale > 0:
            points = points / scale
        
        return PointCloud(
            points=points,
            intensity=pcd.intensity,
            classification=pcd.classification,
            normals=pcd.normals,
            colors=pcd.colors,
            metadata={**pcd.metadata, 'normalized': True}
        )
    
    @staticmethod
    def remove_outliers(pcd: PointCloud, method: str = 'statistical', 
                        nb_neighbors: int = 20, std_ratio: float = 2.0) -> PointCloud:
        """
        Remove outliers from point cloud.
        
        Args:
            pcd: Input point cloud
            method: 'statistical' or 'radius'
            nb_neighbors: Number of neighbors for filtering
            std_ratio: Standard deviation threshold
            
        Returns:
            Filtered point cloud
        """
        if method == 'statistical':
            return PointCloudProcessor._remove_outliers_statistical(
                pcd, nb_neighbors, std_ratio)
        else:
            return pcd
    
    @staticmethod
    def _remove_outliers_statistical(pcd: PointCloud, nb_neighbors: int, 
                                     std_ratio: float) -> PointCloud:
        """Statistical outlier removal."""
        try:
            from scipy.spatial import cKDTree
            
            tree = cKDTree(pcd.points)
            distances, _ = tree.query(pcd.points, k=nb_neighbors)
            mean_dist = np.mean(distances, axis=1)
            std_dist = np.std(mean_dist)
            
            threshold = np.mean(mean_dist) + std_ratio * std_dist
            mask = mean_dist < threshold
            
            return pcd.get_subset(np.where(mask)[0])
        except Exception as e:
            logger.warning(f"Outlier removal failed: {e}")
            return pcd
    
    @staticmethod
    def compute_normals(pcd: PointCloud, k: int = 10) -> PointCloud:
        """Compute point cloud normals."""
        try:
            import open3d as o3d
            
            o3d_pcd = o3d.geometry.PointCloud()
            o3d_pcd.points = o3d.utility.Vector3dVector(pcd.points)
            o3d_pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(k=k))
            
            normals = np.asarray(o3d_pcd.normals)
            
            return PointCloud(
                points=pcd.points,
                intensity=pcd.intensity,
                classification=pcd.classification,
                normals=normals,
                colors=pcd.colors,
                metadata=pcd.metadata
            )
        except Exception as e:
            logger.warning(f"Normal computation failed: {e}")
            return pcd
    
    @staticmethod
    def downsample(pcd: PointCloud, voxel_size: float) -> PointCloud:
        """Downsample point cloud using voxel grid."""
        try:
            import open3d as o3d
            
            o3d_pcd = o3d.geometry.PointCloud()
            o3d_pcd.points = o3d.utility.Vector3dVector(pcd.points)
            
            if pcd.colors is not None:
                o3d_pcd.colors = o3d.utility.Vector3dVector(pcd.colors)
            if pcd.normals is not None:
                o3d_pcd.normals = o3d.utility.Vector3dVector(pcd.normals)
            
            downsampled = o3d_pcd.voxel_down_sample(voxel_size)
            points = np.asarray(downsampled.points)
            
            logger.info(f"Downsampled from {pcd.n_points} to {len(points)} points")
            
            return PointCloud(
                points=points,
                intensity=None,
                classification=None,
                normals=np.asarray(downsampled.normals) if downsampled.has_normals() else None,
                colors=np.asarray(downsampled.colors) if downsampled.has_colors() else None,
                metadata={**pcd.metadata, 'voxel_size': voxel_size}
            )
        except Exception as e:
            logger.warning(f"Downsampling failed: {e}")
            return pcd
    
    @staticmethod
    def crop_by_height(pcd: PointCloud, z_min: float, z_max: float) -> PointCloud:
        """Crop point cloud by height range."""
        mask = (pcd.points[:, 2] >= z_min) & (pcd.points[:, 2] <= z_max)
        return pcd.get_subset(np.where(mask)[0])
    
    @staticmethod
    def crop_by_bounds(pcd: PointCloud, bounds: np.ndarray) -> PointCloud:
        """Crop point cloud by spatial bounds."""
        min_bound, max_bound = bounds
        mask = np.all((pcd.points >= min_bound) & (pcd.points <= max_bound), axis=1)
        return pcd.get_subset(np.where(mask)[0])


class LiDARProcessor:
    """Advanced LiDAR processing and analysis."""
    
    def __init__(self, voxel_size: float = 0.01):
        """
        Initialize processor.
        
        Args:
            voxel_size: Voxel size for downsampling
        """
        self.voxel_size = voxel_size
        self.processor = PointCloudProcessor()
    
    def preprocess_point_cloud(self, pcd: PointCloud, 
                               remove_outliers: bool = True,
                               compute_normals: bool = True,
                               downsample: bool = True) -> PointCloud:
        """
        Complete preprocessing pipeline.
        
        Args:
            pcd: Input point cloud
            remove_outliers: Remove statistical outliers
            compute_normals: Compute surface normals
            downsample: Apply voxel downsampling
            
        Returns:
            Preprocessed point cloud
        """
        processed = pcd
        
        if remove_outliers:
            processed = self.processor.remove_outliers(processed)
            logger.info("Outliers removed")
        
        if downsample:
            processed = self.processor.downsample(processed, self.voxel_size)
            logger.info(f"Downsampled to {processed.n_points} points")
        
        if compute_normals:
            processed = self.processor.compute_normals(processed)
            logger.info("Normals computed")
        
        return processed
    
    def compute_intensity_statistics(self, pcd: PointCloud) -> dict:
        """Compute intensity statistics."""
        if pcd.intensity is None:
            return {}
        
        return {
            'mean': float(np.mean(pcd.intensity)),
            'std': float(np.std(pcd.intensity)),
            'min': float(np.min(pcd.intensity)),
            'max': float(np.max(pcd.intensity)),
            'median': float(np.median(pcd.intensity)),
        }
    
    def estimate_ground_plane(self, pcd: PointCloud, threshold: float = 0.01) -> Tuple[np.ndarray, float]:
        """Estimate ground plane using RANSAC."""
        try:
            import open3d as o3d
            
            o3d_pcd = o3d.geometry.PointCloud()
            o3d_pcd.points = o3d.utility.Vector3dVector(pcd.points)
            
            plane_model, inliers = o3d_pcd.segment_plane(distance_threshold=threshold, 
                                                         ransac_n=3, num_iterations=1000)
            
            return np.array(plane_model[:3]), float(plane_model[3])
        except Exception as e:
            logger.error(f"Ground plane estimation failed: {e}")
            # Fallback to z=0
            return np.array([0, 0, 1]), 0.0
    
    def remove_ground(self, pcd: PointCloud, threshold: float = 0.1) -> PointCloud:
        """Remove ground points from point cloud."""
        normal, offset = self.estimate_ground_plane(pcd)
        
        # Compute distance from ground plane
        distances = np.abs(np.dot(pcd.points, normal) + offset)
        mask = distances > threshold
        
        return pcd.get_subset(np.where(mask)[0])
    
    def extract_vegetation(self, pcd: PointCloud) -> PointCloud:
        """Extract vegetation points using intensity and height."""
        # Filter by height (above ground)
        z_min = np.percentile(pcd.points[:, 2], 10)
        above_ground = PointCloudProcessor.crop_by_height(pcd, z_min, pcd.points[:, 2].max())
        
        # Filter by intensity if available
        if above_ground.intensity is not None:
            intensity_threshold = np.percentile(above_ground.intensity, 30)
            mask = above_ground.intensity > intensity_threshold
            return above_ground.get_subset(np.where(mask)[0])
        
        return above_ground
    
    def compute_point_cloud_density(self, pcd: PointCloud, radius: float = 0.1) -> np.ndarray:
        """Compute local point density for each point."""
        try:
            from scipy.spatial import cKDTree
            
            tree = cKDTree(pcd.points)
            densities = tree.query_ball_point(pcd.points, radius, workers=-1)
            density = np.array([len(d) for d in densities])
            
            return density
        except Exception as e:
            logger.error(f"Density computation failed: {e}")
            return np.ones(pcd.n_points)
    
    def segment_clusters(self, pcd: PointCloud, eps: float = 0.1) -> Tuple[PointCloud, np.ndarray]:
        """Cluster point cloud using DBSCAN."""
        try:
            from sklearn.cluster import DBSCAN
            
            clustering = DBSCAN(eps=eps, min_samples=5).fit(pcd.points)
            labels = clustering.labels_
            
            # Add labels as classification
            pcd_labeled = PointCloud(
                points=pcd.points,
                intensity=pcd.intensity,
                classification=labels,
                normals=pcd.normals,
                colors=pcd.colors,
                metadata=pcd.metadata
            )
            
            return pcd_labeled, labels
        except Exception as e:
            logger.error(f"Clustering failed: {e}")
            return pcd, np.zeros(pcd.n_points, dtype=int)
