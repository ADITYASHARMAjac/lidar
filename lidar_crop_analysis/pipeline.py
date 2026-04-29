"""Main integration module - unified API for all LiDAR analysis functionality."""

import logging
from typing import Optional, Dict, Tuple
import numpy as np

# Import all components
from .core import (
    PointCloud, PointCloudLoader, LiDARProcessor,
    CropPatch, CroppingBoundingBox
)
from .analysis import (
    CanopyAnalyzer, CropHealthAnalyzer, SpectralAnalyzer,
    CanopyMetrics, HealthIndicator
)
from .processing import (
    PointFilter, SpatialFilter, SegmentationEngine, CropSegmentation
)
from .visualization import (
    PointCloudVisualizer, MetricsVisualizer, ReportGenerator
)
from .utils import (
    Config, ConfigLoader, ResultsManager, setup_logging
)


class CropHealthAnalysisPipeline:
    """
    Complete pipeline for LiDAR-based crop health analysis.
    
    This class provides a high-level interface to the entire analysis framework.
    """
    
    def __init__(self, config: Optional[Config] = None, 
                 enable_logging: bool = True):
        """
        Initialize the analysis pipeline.
        
        Args:
            config: Configuration object (uses defaults if None)
            enable_logging: Enable logging output
        """
        self.config = config or ConfigLoader.load_config()
        
        if enable_logging:
            self.logger = setup_logging(log_dir=self.config.output_dir)
        else:
            self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.loader = PointCloudLoader()
        self.processor = LiDARProcessor(voxel_size=self.config.voxel_size)
        self.canopy_analyzer = CanopyAnalyzer(
            grid_size=self.config.grid_size,
            height_bins=self.config.height_bins
        )
        self.health_analyzer = CropHealthAnalyzer()
        self.spectral_analyzer = SpectralAnalyzer()
        self.segmentation_engine = SegmentationEngine()
        self.crop_segmentation = CropSegmentation()
        self.visualizer = PointCloudVisualizer()
        self.metrics_viz = MetricsVisualizer()
        self.reporter = ReportGenerator()
        self.results_mgr = ResultsManager(self.config.output_dir)
        
        self.logger.info("✓ Analysis pipeline initialized")
        self.pcd = None
        self.pcd_clean = None
        self.pcd_vegetation = None
        self.results = {}
    
    def load_data(self, file_path: str) -> PointCloud:
        """Load point cloud data."""
        self.logger.info(f"Loading: {file_path}")
        self.pcd = self.loader.load(file_path)
        self.logger.info(f"  Points: {self.pcd.n_points:,}")
        return self.pcd
    
    def preprocess(self) -> PointCloud:
        """Preprocess point cloud."""
        self.logger.info("Preprocessing...")
        self.pcd_clean = self.processor.preprocess_point_cloud(
            self.pcd,
            remove_outliers=self.config.outlier_removal,
            compute_normals=self.config.compute_normals,
            downsample=True
        )
        self.logger.info(f"  Cleaned: {self.pcd_clean.n_points:,}")
        return self.pcd_clean
    
    def remove_ground(self) -> PointCloud:
        """Remove ground points."""
        self.logger.info("Removing ground...")
        self.pcd_vegetation = self.processor.remove_ground(
            self.pcd_clean, threshold=0.1
        )
        self.logger.info(f"  Vegetation: {self.pcd_vegetation.n_points:,}")
        return self.pcd_vegetation
    
    def analyze_canopy(self) -> CanopyMetrics:
        """Compute canopy metrics."""
        self.logger.info("Analyzing canopy...")
        metrics = self.canopy_analyzer.compute_canopy_metrics(self.pcd_vegetation)
        self.logger.info(f"  Mean height: {metrics.height_mean:.2f} m")
        self.logger.info(f"  LAI: {metrics.leaf_area_index:.2f}")
        self.results['canopy_metrics'] = metrics
        return metrics
    
    def assess_health(self, metrics: CanopyMetrics) -> Tuple[float, str, Dict]:
        """Assess crop health."""
        self.logger.info("Assessing health...")
        score, status = self.health_analyzer.compute_health_score(metrics)
        report = self.health_analyzer.get_detailed_health_report(metrics)
        
        self.logger.info(f"  Score: {score:.0f}/100")
        self.logger.info(f"  Status: {status}")
        
        self.results['health_score'] = score
        self.results['health_status'] = status
        self.results['health_report'] = report
        
        return score, status, report
    
    def segment_crops(self) -> Tuple[int, np.ndarray]:
        """Segment individual crops."""
        self.logger.info("Segmenting crops...")
        pcd_labeled, labels = self.processor.segment_clusters(
            self.pcd_vegetation, eps=self.config.eps
        )
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        self.logger.info(f"  Crops identified: {n_clusters}")
        
        self.results['n_crops'] = n_clusters
        self.results['crop_labels'] = labels
        
        return n_clusters, labels
    
    def extract_crop_features(self, labels: np.ndarray) -> list:
        """Extract individual crop features."""
        self.logger.info("Extracting crop features...")
        unique_labels = np.unique(labels)
        unique_labels = unique_labels[unique_labels != -1]
        
        crop_features = []
        for cluster_id in unique_labels:
            mask = labels == cluster_id
            if np.sum(mask) > 50:
                crop_pcd = self.pcd_vegetation.get_subset(np.where(mask)[0])
                features = self.crop_segmentation.extract_crop_features({
                    'crop_id': int(cluster_id),
                    'point_cloud': crop_pcd,
                })
                crop_features.append(features)
        
        self.logger.info(f"  Features extracted for {len(crop_features)} crops")
        return crop_features
    
    def generate_reports(self, health_report: Dict) -> None:
        """Generate analysis reports."""
        self.logger.info("Generating reports...")
        
        self.reporter.generate_markdown_report(
            health_report,
            f"{self.config.output_dir}/ANALYSIS_REPORT.md"
        )
        self.reporter.generate_html_report(
            health_report,
            f"{self.config.output_dir}/ANALYSIS_REPORT.html"
        )
        self.reporter.generate_json_report(
            health_report,
            f"{self.config.output_dir}/health_report.json"
        )
        
        self.logger.info("  Reports saved")
    
    def generate_visualizations(self, health_report: Dict) -> None:
        """Generate analysis visualizations."""
        self.logger.info("Generating visualizations...")
        
        self.metrics_viz.plot_health_indicators(
            health_report['indicators'],
            f"{self.config.output_dir}/health_indicators.png"
        )
        
        self.logger.info("  Visualizations saved")
    
    def run_complete_analysis(self, input_file: str) -> Dict:
        """
        Run complete analysis workflow.
        
        Args:
            input_file: Path to LiDAR file
            
        Returns:
            Dictionary with analysis results
        """
        self.logger.info("=" * 70)
        self.logger.info("LIDAR CROP HEALTH ANALYSIS - COMPLETE WORKFLOW")
        self.logger.info("=" * 70)
        
        # Execute pipeline
        self.load_data(input_file)
        self.preprocess()
        self.remove_ground()
        metrics = self.analyze_canopy()
        score, status, report = self.assess_health(metrics)
        n_crops, labels = self.segment_crops()
        crop_features = self.extract_crop_features(labels)
        
        # Generate outputs
        self.generate_reports(report)
        self.generate_visualizations(report)
        
        # Compile results
        results = {
            'input_file': input_file,
            'health_score': score,
            'health_status': status,
            'canopy_metrics': metrics.to_dict(),
            'crops_identified': n_crops,
            'crop_features': crop_features,
            'output_directory': self.config.output_dir,
        }
        
        self.logger.info("=" * 70)
        self.logger.info("ANALYSIS COMPLETE")
        self.logger.info("=" * 70)
        
        return results
    
    def save_results(self) -> None:
        """Save all results to disk."""
        self.results_mgr.save_result('complete_analysis', self.results)
        self.results_mgr.save_summary(self.results)


# Convenience function
def analyze_crop_health(input_file: str, output_dir: str = './results',
                       config: Optional[Config] = None) -> Dict:
    """
    Convenience function for complete crop health analysis.
    
    Args:
        input_file: Path to LiDAR file
        output_dir: Output directory for results
        config: Configuration (uses defaults if None)
        
    Returns:
        Analysis results dictionary
    """
    if config is None:
        config = Config(output_dir=output_dir)
    
    pipeline = CropHealthAnalysisPipeline(config=config)
    return pipeline.run_complete_analysis(input_file)
