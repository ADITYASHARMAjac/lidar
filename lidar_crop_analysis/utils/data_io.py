"""Data input/output and management utilities."""

import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional
import pickle

logger = logging.getLogger(__name__)


class DataHandler:
    """Handle data loading and saving."""
    
    @staticmethod
    def load_json(file_path: str) -> Dict:
        """Load JSON file."""
        with open(file_path, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def save_json(data: Dict, file_path: str, indent: int = 2):
        """Save data to JSON file."""
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=indent, default=str)
        logger.info(f"Saved JSON to {file_path}")
    
    @staticmethod
    def load_numpy(file_path: str) -> np.ndarray:
        """Load numpy array."""
        return np.load(file_path)
    
    @staticmethod
    def save_numpy(array: np.ndarray, file_path: str):
        """Save numpy array."""
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(file_path, array)
        logger.info(f"Saved numpy array to {file_path}")
    
    @staticmethod
    def load_pickle(file_path: str) -> Any:
        """Load pickle file."""
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    
    @staticmethod
    def save_pickle(data: Any, file_path: str):
        """Save data to pickle file."""
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Saved pickle to {file_path}")


class ResultsManager:
    """Manage experiment results."""
    
    def __init__(self, output_dir: str):
        """Initialize results manager."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}
    
    def save_result(self, key: str, value: Any, file_format: str = 'json'):
        """Save result to file."""
        if file_format == 'json':
            file_path = self.output_dir / f"{key}.json"
            DataHandler.save_json(value if isinstance(value, dict) else {'value': value}, 
                                 str(file_path))
        elif file_format == 'pickle':
            file_path = self.output_dir / f"{key}.pkl"
            DataHandler.save_pickle(value, str(file_path))
        elif file_format == 'numpy':
            file_path = self.output_dir / f"{key}.npy"
            if isinstance(value, np.ndarray):
                DataHandler.save_numpy(value, str(file_path))
        
        self.results[key] = str(file_path)
        logger.info(f"Saved result '{key}' to {self.results[key]}")
    
    def get_result_path(self, key: str) -> Optional[str]:
        """Get path to saved result."""
        return self.results.get(key)
    
    def save_summary(self, summary: Dict):
        """Save results summary."""
        summary_path = self.output_dir / "summary.json"
        DataHandler.save_json({**summary, 'saved_results': self.results}, 
                             str(summary_path))
