"""
Quick start guide for LiDAR crop health analysis.
This script demonstrates how to run a complete analysis in 5 minutes.
"""

import sys
from pathlib import Path

# Add project to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from lidar_crop_analysis.pipeline import CropHealthAnalysisPipeline, analyze_crop_health
from lidar_crop_analysis.utils import Config
from lidar_crop_analysis.data.synthetic_data_generator import generate_synthetic_field_data


def main():
    """Run quick start analysis."""
    print("=" * 70)
    print("LiDAR CROP HEALTH ANALYSIS - QUICK START")
    print("=" * 70)
    
    # Method 1: Using convenience function (simplest)
    print("\n📊 Method 1: Using convenience function...")
    results = analyze_crop_health(
        input_file='demo_field.laz',  # or generate synthetic
        output_dir='./quick_start_results'
    )
    
    print(f"\nResults:")
    print(f"  Health Score: {results['health_score']:.0f}/100")
    print(f"  Status: {results['health_status']}")
    print(f"  Crops Found: {results['crops_identified']}")
    print(f"  Output: {results['output_directory']}")

    # Method 2: Using pipeline with more control
    print("\n📊 Method 2: Using pipeline class for more control...")
    config = Config(output_dir='./pipeline_results')
    pipeline = CropHealthAnalysisPipeline(config=config)
    
    # Generate synthetic data for demo
    print("\nGenerating synthetic test data...")
    synthetic_pcd = generate_synthetic_field_data(n_crops=15, n_points=50000)
    pipeline.pcd = synthetic_pcd
    
    # Run analysis steps
    print("\nRunning analysis...")
    pipeline.preprocess()
    pipeline.remove_ground()
    metrics = pipeline.analyze_canopy()
    score, status, report = pipeline.assess_health(metrics)
    n_crops, labels = pipeline.segment_crops()
    
    # Generate reports
    pipeline.generate_reports(report)
    pipeline.generate_visualizations(report)
    
    print(f"\n✓ Complete!")
    print(f"  Output: {config.output_dir}")
    
    # Method 3: Manual step-by-step (maximum flexibility)
    print("\n📊 Method 3: Manual step-by-step processing...")
    from lidar_crop_analysis.core import LiDARProcessor, PointCloudLoader
    from lidar_crop_analysis.analysis import CanopyAnalyzer, CropHealthAnalyzer
    
    processor = LiDARProcessor()
    analyzer = CanopyAnalyzer()
    health_analyzer = CropHealthAnalyzer()
    
    # Each step can be customized
    pcd = synthetic_pcd
    pcd_clean = processor.preprocess_point_cloud(pcd, remove_outliers=True)
    pcd_veg = processor.remove_ground(pcd_clean)
    metrics = analyzer.compute_canopy_metrics(pcd_veg)
    score, status = health_analyzer.compute_health_score(metrics)
    
    print(f"\n✓ Results:")
    print(f"  Health Score: {score:.0f}/100")
    print(f"  Status: {status}")
    print(f"  Mean Height: {metrics.height_mean:.2f} m")
    print(f"  LAI: {metrics.leaf_area_index:.2f}")
    print(f"  Canopy Cover: {metrics.canopy_cover_fraction:.1%}")
    
    print("\n" + "=" * 70)
    print("Quick Start Complete! Check output directory for results.")
    print("=" * 70)


if __name__ == '__main__':
    main()
