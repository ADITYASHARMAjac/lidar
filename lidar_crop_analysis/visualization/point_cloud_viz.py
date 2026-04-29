"""Point cloud visualization utilities."""

import numpy as np
import logging
from typing import Optional, Dict
from pathlib import Path

logger = logging.getLogger(__name__)


class PointCloudVisualizer:
    """Visualize point clouds and analysis results."""
    
    @staticmethod
    def visualize_point_cloud(pcd, title: str = "Point Cloud", 
                              point_size: int = 1, export_path: Optional[str] = None):
        """
        Visualize point cloud using matplotlib/open3d.
        
        Args:
            pcd: PointCloud object
            title: Title for visualization
            point_size: Size of points
            export_path: Optional path to save figure
        """
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            
            fig = plt.figure(figsize=(12, 9))
            ax = fig.add_subplot(111, projection='3d')
            
            points = pcd.points
            
            # Color by height if no colors provided
            if pcd.colors is not None:
                colors = pcd.colors
            else:
                z = points[:, 2]
                colors = plt.cm.viridis((z - z.min()) / (z.max() - z.min() + 1e-6))
            
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                      c=colors, s=point_size, alpha=0.6)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(title)
            
            if export_path:
                Path(export_path).parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(export_path, dpi=100, bbox_inches='tight')
                logger.info(f"Visualization saved to {export_path}")
            
            return fig, ax
        except ImportError:
            logger.warning("Matplotlib not available for visualization")
            return None, None
    
    @staticmethod
    def visualize_with_open3d(pcd):
        """Visualize using Open3D viewer."""
        try:
            import open3d as o3d
            
            o3d_pcd = o3d.geometry.PointCloud()
            o3d_pcd.points = o3d.utility.Vector3dVector(pcd.points)
            
            if pcd.colors is not None:
                o3d_pcd.colors = o3d.utility.Vector3dVector(pcd.colors)
            
            if pcd.normals is not None:
                o3d_pcd.normals = o3d.utility.Vector3dVector(pcd.normals)
            
            o3d.visualization.draw_geometries([o3d_pcd])
        except ImportError:
            logger.warning("Open3D not available")
    
    @staticmethod
    def visualize_height_map(pcd, grid_size: float = 0.1, export_path: Optional[str] = None):
        """Visualize point cloud as height map."""
        try:
            import matplotlib.pyplot as plt
            
            x, y, z = pcd.points[:, 0], pcd.points[:, 1], pcd.points[:, 2]
            
            x_bins = int((x.max() - x.min()) / grid_size) + 1
            y_bins = int((y.max() - y.min()) / grid_size) + 1
            
            # Create height map
            height_map = np.zeros((y_bins, x_bins))
            count_map = np.zeros((y_bins, x_bins))
            
            x_idx = ((x - x.min()) / grid_size).astype(int)
            y_idx = ((y - y.min()) / grid_size).astype(int)
            
            x_idx = np.clip(x_idx, 0, x_bins - 1)
            y_idx = np.clip(y_idx, 0, y_bins - 1)
            
            np.add.at(height_map, (y_idx, x_idx), z)
            np.add.at(count_map, (y_idx, x_idx), 1)
            
            height_map[count_map > 0] /= count_map[count_map > 0]
            
            fig, ax = plt.subplots(figsize=(10, 8))
            im = ax.imshow(height_map, cmap='viridis', origin='lower')
            ax.set_title('Height Map')
            fig.colorbar(im, ax=ax, label='Height (m)')
            
            if export_path:
                Path(export_path).parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(export_path, dpi=100, bbox_inches='tight')
                logger.info(f"Height map saved to {export_path}")
            
            return fig, ax
        except ImportError:
            logger.warning("Matplotlib not available")
            return None, None
    
    @staticmethod
    def visualize_segmentation(pcd, labels: np.ndarray, export_path: Optional[str] = None):
        """Visualize segmentation results."""
        try:
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D
            
            fig = plt.figure(figsize=(12, 9))
            ax = fig.add_subplot(111, projection='3d')
            
            points = pcd.points
            
            # Generate colors for different segments
            unique_labels = np.unique(labels)
            colors = plt.cm.tab20(np.linspace(0, 1, len(unique_labels)))
            
            color_map = {label: colors[i % len(colors)] 
                        for i, label in enumerate(unique_labels)}
            
            segment_colors = np.array([color_map.get(label, [0.5, 0.5, 0.5, 1.0]) 
                                      for label in labels])
            
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
                      c=segment_colors, s=1, alpha=0.8)
            
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')
            ax.set_title(f'Segmentation ({len(unique_labels)} segments)')
            
            if export_path:
                Path(export_path).parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(export_path, dpi=100, bbox_inches='tight')
                logger.info(f"Segmentation visualization saved to {export_path}")
            
            return fig, ax
        except ImportError:
            logger.warning("Matplotlib not available")
            return None, None
