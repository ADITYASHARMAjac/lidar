"""Point cloud segmentation and clustering."""

import numpy as np
import logging
from typing import Tuple, Dict, List, Optional
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


class SegmentationEngine:
    """Advanced point cloud segmentation."""
    
    @staticmethod
    def segment_by_height_layers(pcd, n_layers: int = 5) -> List:
        """Segment point cloud into height layers."""
        z = pcd.points[:, 2]
        z_min, z_max = np.min(z), np.max(z)
        
        segments = []
        layer_edges = np.linspace(z_min, z_max, n_layers + 1)
        
        for i in range(n_layers):
            mask = (z >= layer_edges[i]) & (z < layer_edges[i + 1])
            if np.any(mask):
                segment = pcd.get_subset(np.where(mask)[0])
                segments.append({
                    'layer': i,
                    'height_range': (float(layer_edges[i]), float(layer_edges[i + 1])),
                    'point_cloud': segment,
                    'point_count': segment.n_points,
                })
        
        return segments
    
    @staticmethod
    def segment_by_dbscan(pcd, eps: float = 0.1, min_samples: int = 5) -> Tuple:
        """Segment using DBSCAN clustering."""
        try:
            from sklearn.cluster import DBSCAN
            
            clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(pcd.points)
            labels = clustering.labels_
            
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            
            logger.info(f"DBSCAN: {n_clusters} clusters, {n_noise} noise points")
            
            segments = []
            for cluster_id in sorted(set(labels)):
                if cluster_id == -1:
                    continue  # Skip noise
                
                mask = labels == cluster_id
                segment = pcd.get_subset(np.where(mask)[0])
                segments.append({
                    'cluster_id': int(cluster_id),
                    'point_cloud': segment,
                    'point_count': segment.n_points,
                    'centroid': segment.center,
                })
            
            return segments, labels
        except ImportError:
            logger.error("sklearn not available for DBSCAN")
            return [], np.zeros(pcd.n_points)
    
    @staticmethod
    def segment_by_kmeans(pcd, n_clusters: int = 5, max_iter: int = 100) -> Tuple:
        """Segment using K-means clustering."""
        try:
            from sklearn.cluster import KMeans
            
            kmeans = KMeans(n_clusters=n_clusters, max_iter=max_iter, random_state=42)
            labels = kmeans.fit_predict(pcd.points)
            
            segments = []
            for cluster_id in range(n_clusters):
                mask = labels == cluster_id
                if np.any(mask):
                    segment = pcd.get_subset(np.where(mask)[0])
                    segments.append({
                        'cluster_id': int(cluster_id),
                        'point_cloud': segment,
                        'point_count': segment.n_points,
                        'centroid': kmeans.cluster_centers_[cluster_id],
                    })
            
            return segments, labels
        except ImportError:
            logger.error("sklearn not available for K-means")
            return [], np.zeros(pcd.n_points)
    
    @staticmethod
    def segment_connected_components(pcd, distance_threshold: float = 0.1) -> List:
        """Segment into connected components."""
        tree = cKDTree(pcd.points)
        visited = np.zeros(pcd.n_points, dtype=bool)
        segments = []
        component_id = 0
        
        for i in range(pcd.n_points):
            if visited[i]:
                continue
            
            # BFS to find connected component
            queue = [i]
            component = [i]
            visited[i] = True
            
            while queue:
                idx = queue.pop(0)
                # Find neighbors
                neighbors = tree.query_ball_point(pcd.points[idx], distance_threshold)
                
                for neighbor in neighbors:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
                        component.append(neighbor)
            
            if len(component) > 0:
                segment = pcd.get_subset(np.array(component))
                segments.append({
                    'component_id': int(component_id),
                    'point_cloud': segment,
                    'point_count': segment.n_points,
                    'centroid': segment.center,
                })
                component_id += 1
        
        return segments


class CropSegmentation:
    """Segment agricultural crops from point cloud."""
    
    @staticmethod
    def create_grid_patches(pcd, patch_size: float, stride: float = None) -> List[Dict]:
        """Create regular grid patches of point cloud."""
        if stride is None:
            stride = patch_size
        
        x_min, y_min, _ = pcd.points.min(axis=0)
        x_max, y_max, _ = pcd.points.max(axis=0)
        
        patches = []
        patch_id = 0
        
        x = x_min
        while x < x_max:
            y = y_min
            while y < y_max:
                x_max_patch = min(x + patch_size, x_max)
                y_max_patch = min(y + patch_size, y_max)
                
                # Extract points in patch
                mask = (
                    (pcd.points[:, 0] >= x) & (pcd.points[:, 0] < x_max_patch) &
                    (pcd.points[:, 1] >= y) & (pcd.points[:, 1] < y_max_patch)
                )
                
                if np.any(mask):
                    patch_pcd = pcd.get_subset(np.where(mask)[0])
                    patches.append({
                        'patch_id': patch_id,
                        'bounds': np.array([[x, y, pcd.points[:, 2].min()],
                                          [x_max_patch, y_max_patch, pcd.points[:, 2].max()]]),
                        'point_cloud': patch_pcd,
                        'point_count': patch_pcd.n_points,
                    })
                    patch_id += 1
                
                y += stride
            x += stride
        
        return patches
    
    @staticmethod
    def segment_individual_crops(pcd, crop_radius: float = 0.5) -> List[Dict]:
        """Segment individual crops using clustering and morphology."""
        # First use DBSCAN to find clusters
        segments, labels = SegmentationEngine.segment_by_dbscan(
            pcd, eps=crop_radius, min_samples=10
        )
        
        crops = []
        for i, segment in enumerate(segments):
            if segment['point_count'] > 50:  # Minimum points for a crop
                crop_segment = {
                    'crop_id': i,
                    'point_cloud': segment['point_cloud'],
                    'centroid': segment['centroid'],
                    'bounds': np.array([
                        segment['point_cloud'].points.min(axis=0),
                        segment['point_cloud'].points.max(axis=0)
                    ]),
                    'point_count': segment['point_count'],
                }
                crops.append(crop_segment)
        
        return crops
    
    @staticmethod
    def extract_crop_features(crop_segment: Dict) -> Dict:
        """Extract features from a single crop segment."""
        pcd = crop_segment['point_cloud']
        points = pcd.points
        
        # Geometric features
        centroid = pcd.center
        bounds = pcd.bounds
        
        height_range = points[:, 2].max() - points[:, 2].min()
        width_xy = np.linalg.norm(bounds[1][:2] - bounds[0][:2])
        
        # Volume estimate
        volume = np.prod(bounds[1] - bounds[0])
        
        # Density
        density = pcd.n_points / volume if volume > 0 else 0.0
        
        # Height distribution
        z_mean = float(np.mean(points[:, 2]))
        z_std = float(np.std(points[:, 2]))
        
        # Intensity stats
        intensity_stats = {}
        if pcd.intensity is not None:
            intensity_stats = {
                'intensity_mean': float(np.mean(pcd.intensity)),
                'intensity_std': float(np.std(pcd.intensity)),
                'intensity_max': float(np.max(pcd.intensity)),
            }
        
        return {
            'crop_id': crop_segment.get('crop_id'),
            'centroid': centroid,
            'bounds': bounds,
            'height_range': float(height_range),
            'width_xy': float(width_xy),
            'volume': float(volume),
            'point_count': pcd.n_points,
            'density': float(density),
            'height_mean': z_mean,
            'height_std': z_std,
            'intensity_stats': intensity_stats,
        }
