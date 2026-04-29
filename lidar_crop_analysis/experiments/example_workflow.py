"""Complete example workflow for LiDAR crop analysis."""

import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lidar_crop_analysis.core import PointCloudLoader, LiDARProcessor
from lidar_crop_analysis.analysis import CanopyAnalyzer, CropHealthAnalyzer, SpectralAnalyzer
from lidar_crop_analysis.processing import CropSegmentation, SegmentationEngine
from lidar_crop_analysis.visualization import MetricsVisualizer, ReportGenerator
from lidar_crop_analysis.utils import ConfigLoader, ResultsManager
from data.synthetic_data_generator import generate_synthetic_field_data

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_complete_analysis(input_file=None, output_dir='./results'):
    """Run complete LiDAR analysis workflow."""
    
    logger.info("=" * 70)
    logger.info("LiDAR Crop Health Analysis - Complete Workflow")
    logger.info("=" * 70)
    
    # Load configuration
    config = ConfigLoader.load_config()
    config.output_dir = output_dir
    
    # Initialize components
    loader = PointCloudLoader()
    processor = LiDARProcessor(voxel_size=config.voxel_size)
    canopy_analyzer = CanopyAnalyzer(grid_size=config.grid_size)
    health_analyzer = CropHealthAnalyzer()
    spectral_analyzer = SpectralAnalyzer()
    results_mgr = ResultsManager(output_dir)
    
    # Load point cloud
    logger.info("\n1. Loading Point Cloud Data...")
    if input_file:
        pcd = loader.load(input_file)
        logger.info(f"   Loaded from: {input_file}")
    else:
        # Generate synthetic data for demo
        pcd = generate_synthetic_field_data(n_crops=20, n_points=100000)
        logger.info("   Generated synthetic test data")
    
    logger.info(f"   Total points: {pcd.n_points:,}")
    logger.info(f"   Height range: {pcd.points[:, 2].min():.2f} - {pcd.points[:, 2].max():.2f} m")
    
    # Preprocess
    logger.info("\n2. Preprocessing Point Cloud...")
    pcd_clean = processor.preprocess_point_cloud(
        pcd, 
        remove_outliers=config.outlier_removal,
        compute_normals=config.compute_normals,
        downsample=True
    )
    logger.info(f"   Cleaned points: {pcd_clean.n_points:,} ({100*pcd_clean.n_points/pcd.n_points:.1f}%)")
    
    # Remove ground
    logger.info("\n3. Ground Classification and Removal...")
    pcd_vegetation = processor.remove_ground(pcd_clean, threshold=0.1)
    logger.info(f"   Vegetation points: {pcd_vegetation.n_points:,}")
    
    # Analyze canopy
    logger.info("\n4. Computing Canopy Metrics...")
    canopy_metrics = canopy_analyzer.compute_canopy_metrics(pcd_vegetation)
    logger.info(f"   Mean height: {canopy_metrics.height_mean:.2f} m")
    logger.info(f"   LAI: {canopy_metrics.leaf_area_index:.2f}")
    logger.info(f"   Canopy cover: {canopy_metrics.canopy_cover_fraction:.1%}")
    
    # Assess health
    logger.info("\n5. Assessing Crop Health...")
    health_score, status = health_analyzer.compute_health_score(canopy_metrics)
    logger.info(f"   Health Score: {health_score:.1f}/100")
    logger.info(f"   Status: {status}")
    
    # Get detailed report
    health_report = health_analyzer.get_detailed_health_report(canopy_metrics)
    
    # Spectral analysis
    logger.info("\n6. Spectral Analysis...")
    veg_class = spectral_analyzer.classify_vegetation_health(pcd_vegetation)
    logger.info(f"   Classification: {veg_class['classification']}")
    logger.info(f"   Confidence: {veg_class['confidence']:.1%}")
    
    # Segment crops
    logger.info("\n7. Segmenting Individual Crops...")
    pcd_labeled, labels = processor.segment_clusters(pcd_vegetation, eps=0.5)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    logger.info(f"   Identified crops: {n_clusters}")
    
    # Save results
    logger.info("\n8. Generating Reports...")
    reporter = ReportGenerator()
    reporter.generate_markdown_report(health_report, f'{output_dir}/report.md')
    reporter.generate_html_report(health_report, f'{output_dir}/report.html')
    reporter.generate_json_report(health_report, f'{output_dir}/report.json')
    logger.info(f"   Reports saved to {output_dir}")
    
    # Visualize
    logger.info("\n9. Creating Visualizations...")
    viz = MetricsVisualizer()
    viz.plot_health_indicators(health_report['indicators'], f'{output_dir}/health_indicators.png')
    logger.info("   Visualizations saved")
    
    logger.info("\n" + "="*70)
    logger.info("Analysis Complete!")
    logger.info("="*70)
    
    return {
        'health_score': health_score,
        'health_status': status,
        'canopy_metrics': canopy_metrics,
        'crops_identified': n_clusters,
        'output_directory': output_dir,
    }


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='LiDAR Crop Analysis Workflow')
    parser.add_argument('--input', type=str, help='Input LiDAR file path')
    parser.add_argument('--output', type=str, default='./results', help='Output directory')
    
    args = parser.parse_args()
    
    results = run_complete_analysis(input_file=args.input, output_dir=args.output)
    
    print("\nFinal Results:")
    print(f"  Health Score: {results['health_score']:.1f}/100")
    print(f"  Status: {results['health_status']}")
    print(f"  Crops Identified: {results['crops_identified']}")
    print(f"  Output: {results['output_directory']}")
