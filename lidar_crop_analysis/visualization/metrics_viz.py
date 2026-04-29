"""Metrics visualization and reporting."""

import numpy as np
import logging
from typing import Dict, List, Optional
from pathlib import Path
import json

logger = logging.getLogger(__name__)


class MetricsVisualizer:
    """Visualize analysis metrics."""
    
    @staticmethod
    def plot_height_distribution(height_bins: np.ndarray, counts: np.ndarray, 
                                export_path: Optional[str] = None):
        """Plot height distribution histogram."""
        try:
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(height_bins, counts, width=np.diff(height_bins).mean())
            ax.set_xlabel('Height (m)')
            ax.set_ylabel('Point Count')
            ax.set_title('Height Distribution')
            ax.grid(True, alpha=0.3)
            
            if export_path:
                Path(export_path).parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(export_path, dpi=100, bbox_inches='tight')
                logger.info(f"Height distribution plot saved to {export_path}")
            
            return fig, ax
        except ImportError:
            logger.warning("Matplotlib not available")
            return None, None
    
    @staticmethod
    def plot_health_indicators(indicators: Dict, export_path: Optional[str] = None):
        """Plot health indicators as bar chart."""
        try:
            import matplotlib.pyplot as plt
            
            names = list(indicators.keys())
            values = [ind['normalized_score'] for ind in indicators.values()]
            
            fig, ax = plt.subplots(figsize=(12, 6))
            bars = ax.bar(range(len(names)), values, color='steelblue')
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}',
                       ha='center', va='bottom')
            
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=45, ha='right')
            ax.set_ylabel('Score')
            ax.set_title('Crop Health Indicators')
            ax.set_ylim([0, 110])
            ax.grid(True, alpha=0.3, axis='y')
            
            if export_path:
                Path(export_path).parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(export_path, dpi=100, bbox_inches='tight')
                logger.info(f"Health indicators plot saved to {export_path}")
            
            return fig, ax
        except ImportError:
            logger.warning("Matplotlib not available")
            return None, None
    
    @staticmethod
    def plot_vertical_profile(profile: List[Dict], export_path: Optional[str] = None):
        """Plot vertical profile of canopy."""
        try:
            import matplotlib.pyplot as plt
            
            layers = [p['layer'] for p in profile]
            heights = [p['height_range'][0] for p in profile]
            fractions = [p['fraction'] for p in profile]
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(layers, fractions, color='green', alpha=0.7)
            ax.set_xlabel('Layer')
            ax.set_ylabel('Point Fraction')
            ax.set_title('Vertical Profile of Canopy')
            ax.grid(True, alpha=0.3)
            
            if export_path:
                Path(export_path).parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(export_path, dpi=100, bbox_inches='tight')
                logger.info(f"Vertical profile saved to {export_path}")
            
            return fig, ax
        except ImportError:
            logger.warning("Matplotlib not available")
            return None, None
    
    @staticmethod
    def plot_intensity_distribution(intensity: np.ndarray, export_path: Optional[str] = None):
        """Plot intensity distribution."""
        try:
            import matplotlib.pyplot as plt
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(intensity, bins=50, color='steelblue', alpha=0.7, edgecolor='black')
            ax.set_xlabel('Intensity')
            ax.set_ylabel('Count')
            ax.set_title('Intensity Distribution')
            ax.grid(True, alpha=0.3)
            
            if export_path:
                Path(export_path).parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(export_path, dpi=100, bbox_inches='tight')
                logger.info(f"Intensity distribution saved to {export_path}")
            
            return fig, ax
        except ImportError:
            logger.warning("Matplotlib not available")
            return None, None


class ReportGenerator:
    """Generate comprehensive analysis reports."""
    
    @staticmethod
    def generate_json_report(health_report: Dict, output_path: str):
        """Generate JSON report."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(health_report, f, indent=2, default=str)
        
        logger.info(f"JSON report saved to {output_path}")
    
    @staticmethod
    def generate_markdown_report(health_report: Dict, output_path: str):
        """Generate Markdown report."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            f.write("# Crop Health Analysis Report\n\n")
            
            # Summary
            f.write("## Summary\n\n")
            f.write(f"**Health Score:** {health_report['overall_health_score']:.1f}/100\n\n")
            f.write(f"**Status:** {health_report['health_status']}\n\n")
            
            # Indicators
            f.write("## Health Indicators\n\n")
            for key, indicator in health_report['indicators'].items():
                f.write(f"### {indicator['name']}\n\n")
                f.write(f"- **Value:** {indicator['value']:.2f}\n")
                f.write(f"- **Score:** {indicator['normalized_score']:.1f}/100\n")
                f.write(f"- **Weight:** {indicator['weight']:.2%}\n")
                f.write(f"- **Description:** {indicator['description']}\n\n")
            
            # Metrics
            f.write("## Canopy Metrics\n\n")
            for key, value in health_report['metrics_summary'].items():
                if isinstance(value, (int, float)):
                    f.write(f"- **{key.replace('_', ' ').title()}:** {value:.4f}\n")
            
            f.write("\n")
            
            # Recommendations
            f.write("## Recommendations\n\n")
            for i, rec in enumerate(health_report['recommendations'], 1):
                f.write(f"{i}. {rec}\n")
        
        logger.info(f"Markdown report saved to {output_path}")
    
    @staticmethod
    def generate_html_report(health_report: Dict, output_path: str):
        """Generate HTML report."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        html_content = f"""
        <html>
        <head>
            <title>Crop Health Analysis Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                h1 {{ color: #2c3e50; }}
                h2 {{ color: #34495e; border-bottom: 2px solid #3498db; padding-bottom: 10px; }}
                .score {{ font-size: 24px; font-weight: bold; color: #27ae60; }}
                table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                th, td {{ border: 1px solid #bdc3c7; padding: 12px; text-align: left; }}
                th {{ background-color: #3498db; color: white; }}
                tr:nth-child(even) {{ background-color: #ecf0f1; }}
            </style>
        </head>
        <body>
            <h1>Crop Health Analysis Report</h1>
            
            <h2>Summary</h2>
            <p><span class="score">Health Score: {health_report['overall_health_score']:.1f}/100</span></p>
            <p><strong>Status:</strong> {health_report['health_status']}</p>
            
            <h2>Health Indicators</h2>
            <table>
                <tr><th>Indicator</th><th>Value</th><th>Score</th><th>Weight</th></tr>
        """
        
        for key, indicator in health_report['indicators'].items():
            html_content += f"""
                <tr>
                    <td>{indicator['name']}</td>
                    <td>{indicator['value']:.2f}</td>
                    <td>{indicator['normalized_score']:.1f}</td>
                    <td>{indicator['weight']:.1%}</td>
                </tr>
            """
        
        html_content += """
            </table>
            
            <h2>Recommendations</h2>
            <ul>
        """
        
        for rec in health_report['recommendations']:
            html_content += f"<li>{rec}</li>\n"
        
        html_content += """
            </ul>
        </body>
        </html>
        """
        
        with open(output_path, 'w') as f:
            f.write(html_content)
        
        logger.info(f"HTML report saved to {output_path}")
