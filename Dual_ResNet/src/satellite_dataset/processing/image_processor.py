import logging
import time
from typing import Optional, Tuple, Union
from pathlib import Path
import numpy as np
import rasterio
from rasterio.errors import RasterioIOError

from satellite_dataset.data.cache import LRUCache
from satellite_dataset.core.types import ImageLoadError

logger = logging.getLogger(__name__)

class ImageProcessor:
    """Handles loading and processing of satellite imagery with caching and type-specific normalization.
    
    This class manages the loading, caching, and normalization of both Sentinel-1 (SAR) and 
    Sentinel-2 (optical) imagery. It implements different normalization strategies for each type:
    - SAR data: Clips to [-25, 0] dB range and normalizes to [0, 1]
    - Sentinel-2: Divides by 10000 (except NDVI band) and clips to [0, 1]
    """
    
    def __init__(
        self,
        cache_size_mb: int = 1024,
        max_retries: int = 3,
        retry_delay: float = 0.1
    ):
        """Initialize the ImageProcessor.
        
        Args:
            cache_size_mb: Maximum cache size in megabytes
            max_retries: Maximum number of load retries
            retry_delay: Delay between retries in seconds
        """
        self.cache = LRUCache(max_memory_mb=cache_size_mb)
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def load_image(
        self,
        path: Union[str, Path],
        dataset_name: str = "unnamed"
    ) -> np.ndarray:
        """Load and cache an image with retry logic.
        
        Args:
            path: Path to the image file
            dataset_name: Dataset name for logging
            
        Returns:
            Normalized image array
            
        Raises:
            ImageLoadError: If loading fails after all retries
        """
        path_str = str(Path(path))
        
        # Try cache first
        cached_img = self.cache.get(path_str)
        if cached_img is not None:
            return cached_img
            
        # Determine image type from path
        is_sar = self._is_sar_image(path_str)
        
        # Load with retries
        for attempt in range(self.max_retries):
            try:
                with rasterio.open(path_str) as src:
                    img = src.read()
                    
                    if img.size == 0:
                        raise ImageLoadError(f"Empty image at {path_str}")
                    
                    # Normalize based on type
                    normalized = self._normalize_image(img, is_sar)
                    
                    # Cache and return
                    self.cache.put(path_str, normalized)
                    return normalized
                    
            except RasterioIOError as e:
                if attempt == self.max_retries - 1:
                    raise ImageLoadError(
                        f"Failed to load {path_str} after {self.max_retries} attempts: {str(e)}"
                    )
                time.sleep(self.retry_delay * (attempt + 1))
                
            except Exception as e:
                raise ImageLoadError(f"Error loading {path_str}: {str(e)}")

    def load_temporal_patch(
        self,
        path: Union[str, Path],
        y: int,
        x: int,
        patch_size: int,
        time_delta: float,
        dataset_name: str = "unnamed"
    ) -> np.ndarray:
        """Load and process a temporal context patch with time information.
        
        Args:
            path: Path to the image file
            y: Y coordinate of patch
            x: X coordinate of patch
            patch_size: Size of patch to extract
            time_delta: Time difference in days
            dataset_name: Dataset name for logging
            
        Returns:
            Patch array with additional time channel
            
        Raises:
            ImageLoadError: If loading or processing fails
        """
        try:
            # Load and extract patch
            img = self.load_image(path, dataset_name)
            patch = self.extract_patch(img, y, x, patch_size)
            
            # Add normalized time delta channel
            time_delta_norm = time_delta / 30.0  # Normalize to months
            time_channel = np.full((1, patch_size, patch_size), time_delta_norm)
            
            return np.concatenate([patch, time_channel])
            
        except Exception as e:
            raise ImageLoadError(f"Error processing temporal patch: {str(e)}")

    def extract_patch(
        self,
        img: np.ndarray,
        y: int,
        x: int,
        patch_size: int
    ) -> np.ndarray:
        """Extract a patch from an image array.
        
        Args:
            img: Input image array (C, H, W)
            y: Y coordinate of top-left corner
            x: X coordinate of top-left corner
            patch_size: Size of patch to extract
            
        Returns:
            Extracted patch array
            
        Raises:
            ValueError: If patch coordinates are invalid
        """
        if y < 0 or x < 0 or y + patch_size > img.shape[1] or x + patch_size > img.shape[2]:
            raise ValueError(
                f"Invalid patch coordinates ({x}, {y}) for image shape {img.shape}"
            )
        
        return img[:, y:y+patch_size, x:x+patch_size].copy()

    def validate_dimensions(
        self,
        path: Union[str, Path],
        expected_height: int,
        expected_width: int
    ) -> bool:
        """Validate image dimensions against expected values.
        
        Args:
            path: Path to image file
            expected_height: Expected image height
            expected_width: Expected image width
            
        Returns:
            True if dimensions match, False otherwise
        """
        try:
            with rasterio.open(str(path)) as src:
                return (src.height == expected_height and 
                       src.width == expected_width)
        except Exception as e:
            logger.error(f"Error validating dimensions for {path}: {str(e)}")
            return False

    def _normalize_image(self, img: np.ndarray, is_sar: bool) -> np.ndarray:
        """Apply type-specific normalization to image data.
        
        Args:
            img: Input image array
            is_sar: Whether the image is SAR data
            
        Returns:
            Normalized image array in float32 type
        """
        if is_sar:
            return self._normalize_sar(img)
        else:
            return self._normalize_sentinel2(img)

    def _normalize_sar(self, img: np.ndarray) -> np.ndarray:
        """Normalize SAR image data.
        
        - Clips values to [-25, 0] dB range
        - Normalizes to [0, 1] range
        - Converts to float32
        """
        # Convert to float32 at the start
        img = img.astype(np.float32)
        img_clipped = np.clip(img, -25, 0)
        return (img_clipped - (-25)) / 25.0  # Maps [-25, 0] to [0, 1]

    def _normalize_sentinel2(self, img: np.ndarray) -> np.ndarray:
        """Normalize Sentinel-2 optical image data.
        
        - Converts to float32
        - Divides all bands except last by 10000
        - Last band (NDVI) is preserved as-is
        - Clips final values to [0, 1]
        """
        # Convert to float32 at the start
        normalized = img.astype(np.float32)
        
        # Normalize all bands except last (NDVI)
        if normalized.shape[0] > 1:
            normalized[:-1] = normalized[:-1] / 10000.0
        
        # Ensure all values are in [0, 1]
        return np.clip(normalized, 0, 1)

    @staticmethod
    def _is_sar_image(path: str) -> bool:
        """Determine if image is SAR data based on path.
        
        Checks for 's1' or 'sar' in the path (case-insensitive).
        
        Args:
            path: Image file path
            
        Returns:
            True if SAR image, False otherwise
        """
        path_lower = path.lower()
        return 's1' in path_lower or 'sar' in path_lower

    def __del__(self):
        """Cleanup when instance is destroyed."""
        self.cache = None  # Release cache memory