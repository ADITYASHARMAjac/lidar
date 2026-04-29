"""Generate synthetic LiDAR point cloud data for testing."""

import numpy as np
from pathlib import Path
from lidar_crop_analysis.core import PointCloud


def generate_synthetic_field_data(n_crops: int = 20, n_points: int = 100000, 
                                  output_path: str = None) -> PointCloud:
    """
    Generate synthetic agricultural field data for testing.
    
    Args:
        n_crops: Number of crop plants to simulate
        n_points: Approximate total number of points
        output_path: Optional path to save the point cloud
        
    Returns:
        Synthetic point cloud
    """
    np.random.seed(42)
    
    # Ground points (soil)
    n_ground = n_points // 2
    x_ground = np.random.uniform(0, 100, n_ground)
    y_ground = np.random.uniform(0, 100, n_ground)
    z_ground = np.random.normal(5.0, 0.2, n_ground)
    intensity_ground = np.random.uniform(30, 80, n_ground)
    
    # Vegetation points (crop canopy)
    crop_centers = np.random.uniform([0, 0], [100, 100], (n_crops, 2))
    crop_heights = np.random.uniform(1.5, 3.0, n_crops)
    crop_health = np.random.uniform(0.5, 1.0, n_crops)  # Health factor
    
    points_veg = []
    intensity_veg = []
    
    for center, height, health in zip(crop_centers, crop_heights, crop_health):
        n_pts = (n_points // 2) // n_crops
        # Gaussian points around crop center
        theta = np.random.uniform(0, 2*np.pi, n_pts)
        r = np.random.exponential(0.3, n_pts)
        
        x = center[0] + r * np.cos(theta)
        y = center[1] + r * np.sin(theta)
        
        # Height proportional to crop health
        z = z_ground.mean() + height * np.random.uniform(0.1, health, n_pts)
        intensity = np.random.uniform(100 * health, 200 * health, n_pts)
        
        points_veg.extend(list(zip(x, y, z)))
        intensity_veg.extend(intensity)
    
    # Combine all points
    points = np.vstack([
        np.column_stack([x_ground, y_ground, z_ground]),
        np.array(points_veg[:len(points_veg)])
    ])
    
    intensity = np.concatenate([intensity_ground, intensity_veg])
    classification = np.zeros(len(points), dtype=int)
    classification[:len(z_ground)] = 2  # Ground
    classification[len(z_ground):] = 5  # Vegetation
    
    # Create point cloud
    pcd = PointCloud(
        points=points,
        intensity=intensity,
        classification=classification,
        metadata={
            'source': 'synthetic_field',
            'n_crops': n_crops,
            'crs': 'WGS84'
        }
    )
    
    # Save if requested
    if output_path:
        pcd_loader = __import__('lidar_crop_analysis.core', fromlist=['PointCloudLoader']).PointCloudLoader()
        pcd_loader.save_point_cloud(pcd, output_path, 'ply')
    
    return pcd


def generate_synthetic_diseased_crops(n_crops: int = 20, disease_percentage: float = 0.3,
                                      n_points: int = 100000) -> PointCloud:
    """
    Generate synthetic data with diseased crops (lower height/density).
    
    Args:
        n_crops: Number of crops
        disease_percentage: Fraction of crops with disease
        n_points: Total points
        
    Returns:
        Point cloud with diseased crops
    """
    np.random.seed(123)
    
    # Ground
    n_ground = n_points // 2
    x_ground = np.random.uniform(0, 100, n_ground)
    y_ground = np.random.uniform(0, 100, n_ground)
    z_ground = np.random.normal(5.0, 0.2, n_ground)
    intensity_ground = np.random.uniform(30, 80, n_ground)
    
    # Crops
    crop_centers = np.random.uniform([0, 0], [100, 100], (n_crops, 2))
    n_diseased = int(n_crops * disease_percentage)
    
    points_veg = []
    intensity_veg = []
    
    for i, center in enumerate(crop_centers):
        n_pts = (n_points // 2) // n_crops
        is_diseased = i < n_diseased
        
        # Diseased crops have reduced height and density
        if is_diseased:
            height = np.random.uniform(0.5, 1.2)  # Stunted growth
            density_factor = 0.5  # Reduced point density
            intensity_level = 80  # Lower reflectance
        else:
            height = np.random.uniform(2.0, 3.5)  # Normal growth
            density_factor = 1.0
            intensity_level = 150
        
        theta = np.random.uniform(0, 2*np.pi, int(n_pts * density_factor))
        r = np.random.exponential(0.3, int(n_pts * density_factor))
        
        x = center[0] + r * np.cos(theta)
        y = center[1] + r * np.sin(theta)
        z = z_ground.mean() + height * np.random.uniform(0.1, 1.0, len(theta))
        intensity = np.random.uniform(intensity_level - 30, intensity_level + 30, len(theta))
        
        points_veg.extend(list(zip(x, y, z)))
        intensity_veg.extend(intensity)
    
    # Combine points
    points = np.vstack([
        np.column_stack([x_ground, y_ground, z_ground]),
        np.array(points_veg)
    ])
    
    intensity = np.concatenate([intensity_ground, intensity_veg])
    classification = np.zeros(len(points), dtype=int)
    classification[:len(z_ground)] = 2
    classification[len(z_ground):] = 5
    
    return PointCloud(
        points=points,
        intensity=intensity,
        classification=classification,
        metadata={'source': 'synthetic_diseased', 'n_diseased': n_diseased}
    )


if __name__ == '__main__':
    # Generate and save test data
    pcd = generate_synthetic_field_data(output_path='test_field.ply')
    print(f"Generated test data: {pcd.n_points} points")
    
    pcd_diseased = generate_synthetic_diseased_crops()
    print(f"Generated diseased crop data: {pcd_diseased.n_points} points")
