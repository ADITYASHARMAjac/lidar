"""Configuration management."""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional
import json
from pathlib import Path


@dataclass
class Config:
    """Configuration parameters."""
    
    # LiDAR processing
    voxel_size: float = 0.01
    outlier_removal: bool = True
    compute_normals: bool = True
    
    # Canopy analysis
    grid_size: float = 0.1
    height_bins: int = 50
    n_layers: int = 10
    
    # Segmentation
    segmentation_method: str = 'dbscan'  # dbscan, kmeans
    eps: float = 0.1
    min_samples: int = 10
    n_clusters: int = 5
    
    # Health analysis
    intensity_weight: float = 0.15
    density_weight: float = 0.20
    
    # Visualization
    point_size: int = 1
    visualize_height_map: bool = True
    visualize_segments: bool = True
    
    # I/O
    output_dir: str = "./results"
    save_point_clouds: bool = False
    
    # Advanced
    use_gpu: bool = False
    random_seed: int = 42
    
    extra_params: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)
    
    def to_json(self, file_path: str):
        """Save configuration to JSON."""
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @staticmethod
    def from_json(file_path: str) -> 'Config':
        """Load configuration from JSON."""
        with open(file_path, 'r') as f:
            data = json.load(f)
        return Config(**data)


class ConfigLoader:
    """Load and manage configurations."""
    
    @staticmethod
    def load_config(config_path: Optional[str] = None) -> Config:
        """Load configuration from file or return defaults."""
        if config_path and Path(config_path).exists():
            return Config.from_json(config_path)
        return Config()
    
    @staticmethod
    def create_config(**kwargs) -> Config:
        """Create configuration with custom parameters."""
        return Config(**kwargs)
