"""Point cloud loading and file handling utilities."""

import numpy as np
import logging
from typing import Optional, Union, Dict, List
from pathlib import Path
from .data_structures import PointCloud

logger = logging.getLogger(__name__)


class LiDARFileHandler:
    """Handle various LiDAR file formats."""
    
    SUPPORTED_FORMATS = {'.las', '.laz', '.xyz', '.ply', '.pcd', '.pts', '.txt'}
    
    @staticmethod
    def load_file(file_path: Union[str, Path]) -> PointCloud:
        """
        Load LiDAR data from file.
        
        Args:
            file_path: Path to LiDAR file
            
        Returns:
            PointCloud object
        """
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()
        
        if suffix == '.xyz' or suffix == '.txt':
            return LiDARFileHandler._load_xyz(file_path)
        elif suffix == '.las' or suffix == '.laz':
            return LiDARFileHandler._load_las(file_path)
        elif suffix == '.ply':
            return LiDARFileHandler._load_ply(file_path)
        elif suffix == '.pcd':
            return LiDARFileHandler._load_pcd(file_path)
        else:
            raise ValueError(f"Unsupported format: {suffix}")
    
    @staticmethod
    def _load_xyz(file_path: Path) -> PointCloud:
        """Load XYZ format."""
        try:
            import laspy
            las = laspy.read(str(file_path))
            points = np.vstack([las.x, las.y, las.z]).transpose()
            
            data = {
                'points': points,
                'intensity': las.intensity if hasattr(las, 'intensity') else None,
                'classification': las.classification if hasattr(las, 'classification') else None,
            }
            
            metadata = {'source': str(file_path), 'format': 'xyz'}
            return PointCloud(**data, metadata=metadata)
        except Exception as e:
            logger.error(f"Error loading XYZ file: {e}")
            # Fallback to numpy loadtxt
            points = np.loadtxt(file_path)
            if points.ndim == 1:
                points = points.reshape(1, -1)
            if points.shape[1] >= 3:
                points = points[:, :3]
            else:
                raise ValueError(f"Invalid XYZ format in {file_path}")
            return PointCloud(points=points, metadata={'source': str(file_path)})
    
    @staticmethod
    def _load_las(file_path: Path) -> PointCloud:
        """Load LAS/LAZ format."""
        try:
            import laspy
            las = laspy.read(str(file_path))
            points = np.vstack([las.x, las.y, las.z]).transpose()
            
            data = {
                'points': points,
                'intensity': np.array(las.intensity) if hasattr(las, 'intensity') else None,
                'classification': np.array(las.classification) if hasattr(las, 'classification') else None,
            }
            
            metadata = {
                'source': str(file_path),
                'format': 'las',
                'crs': str(las.header.crs) if hasattr(las.header, 'crs') else None,
            }
            return PointCloud(**data, metadata=metadata)
        except ImportError:
            logger.error("laspy not installed. Cannot load LAS files.")
            raise
    
    @staticmethod
    def _load_ply(file_path: Path) -> PointCloud:
        """Load PLY format."""
        try:
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(str(file_path))
            points = np.asarray(pcd.points)
            colors = np.asarray(pcd.colors) if pcd.has_colors() else None
            normals = np.asarray(pcd.normals) if pcd.has_normals() else None
            
            data = {
                'points': points,
                'colors': colors,
                'normals': normals,
            }
            
            metadata = {'source': str(file_path), 'format': 'ply'}
            return PointCloud(**data, metadata=metadata)
        except ImportError:
            logger.error("open3d not installed. Cannot load PLY files.")
            raise
    
    @staticmethod
    def _load_pcd(file_path: Path) -> PointCloud:
        """Load PCD format."""
        try:
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(str(file_path))
            points = np.asarray(pcd.points)
            colors = np.asarray(pcd.colors) if pcd.has_colors() else None
            normals = np.asarray(pcd.normals) if pcd.has_normals() else None
            
            data = {
                'points': points,
                'colors': colors,
                'normals': normals,
            }
            
            metadata = {'source': str(file_path), 'format': 'pcd'}
            return PointCloud(**data, metadata=metadata)
        except ImportError:
            logger.error("open3d not installed. Cannot load PCD files.")
            raise


class PointCloudLoader:
    """High-level point cloud loading interface."""
    
    def __init__(self, cache_enabled: bool = True):
        """
        Initialize loader.
        
        Args:
            cache_enabled: Enable caching of loaded point clouds
        """
        self.cache_enabled = cache_enabled
        self._cache: Dict[str, PointCloud] = {}
    
    def load(self, file_path: Union[str, Path], use_cache: bool = True) -> PointCloud:
        """
        Load point cloud from file.
        
        Args:
            file_path: Path to point cloud file
            use_cache: Use cached data if available
            
        Returns:
            PointCloud object
        """
        file_path = str(Path(file_path).absolute())
        
        if use_cache and self.cache_enabled and file_path in self._cache:
            logger.info(f"Loading from cache: {file_path}")
            return self._cache[file_path]
        
        logger.info(f"Loading point cloud: {file_path}")
        pcd = LiDARFileHandler.load_file(file_path)
        
        if self.cache_enabled:
            self._cache[file_path] = pcd
        
        return pcd
    
    def load_multiple(self, file_paths: List[Union[str, Path]]) -> List[PointCloud]:
        """Load multiple point cloud files."""
        return [self.load(fp) for fp in file_paths]
    
    def clear_cache(self):
        """Clear cache."""
        self._cache.clear()
    
    def save_point_cloud(self, pcd: PointCloud, output_path: Union[str, Path], 
                        file_format: str = 'ply'):
        """Save point cloud to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            import open3d as o3d
            
            o3d_pcd = o3d.geometry.PointCloud()
            o3d_pcd.points = o3d.utility.Vector3dVector(pcd.points)
            
            if pcd.colors is not None:
                o3d_pcd.colors = o3d.utility.Vector3dVector(pcd.colors)
            if pcd.normals is not None:
                o3d_pcd.normals = o3d.utility.Vector3dVector(pcd.normals)
            
            o3d.io.write_point_cloud(str(output_path), o3d_pcd)
            logger.info(f"Saved point cloud to {output_path}")
        except ImportError:
            # Fallback: save as XYZ
            np.savetxt(str(output_path), pcd.points, fmt='%.6f')
            logger.info(f"Saved point cloud as XYZ to {output_path}")
