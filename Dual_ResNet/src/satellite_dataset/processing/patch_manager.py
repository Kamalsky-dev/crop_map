import logging
from typing import List, Dict, Optional
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple

from satellite_dataset.core.types import (
    SampleMetadata, ImageDimensions, PatchIndex, 
    TemporalContext, InvalidDimensionsError
)
from satellite_dataset.processing.image_processor import ImageProcessor

logger = logging.getLogger(__name__)

class PatchManager:
    """Manages patch computation and extraction from satellite images."""
    
    def __init__(
        self,
        patch_size: int,
        stride: int,
        image_processor: ImageProcessor,
        dataset_name: str = "unnamed"
    ):
        """Initialize PatchManager.
        
        Args:
            patch_size: Size of patches to extract
            stride: Stride between patches
            image_processor: ImageProcessor instance for dimension validation
            dataset_name: Name of dataset for logging
        """
        self.patch_size = patch_size
        self.stride = stride
        self.image_processor = image_processor
        self.dataset_name = dataset_name

    def compute_patch_indices(
        self,
        samples: List[Dict],  # Raw sample dictionaries from JSON
        dimensions: Tuple[int, int]  # (height, width)
    ) -> List[PatchIndex]:
        """Compute valid patch indices for all samples.
        
        Args:
            samples: List of sample dictionaries
            dimensions: (height, width) tuple of expected dimensions
            
        Returns:
            List of valid patch indices
            
        Raises:
            InvalidDimensionsError: If image dimensions don't match expected values
        """
        logger.info(f"{self.dataset_name}: Computing patch indices...")
        indices: List[PatchIndex] = []
        height, width = dimensions
        
        try:
            for sample_idx, sample in enumerate(samples):
                # Validate dimensions of all images in sample
                if not self._validate_sample_dimensions(sample, height, width):
                    continue
                
                # Generate patches for valid sample
                sample_indices = self._compute_sample_patches(sample_idx, height, width)
                indices.extend(sample_indices)
            
            if not indices:
                raise InvalidDimensionsError("No valid patches found in dataset")
                
            logger.info(f"{self.dataset_name}: Created {len(indices)} patches")
            return indices
            
        except Exception as e:
            logger.error(f"{self.dataset_name}: Error computing patches: {str(e)}")
            raise

    def _validate_sample_dimensions(
        self,
        sample: Dict,  # Raw sample dictionary
        height: int,
        width: int
    ) -> bool:
        """Validate dimensions of all images in a sample."""
        try:
            # Check input image
            if not self.image_processor.validate_dimensions(
                sample['input']['s1_path'], height, width
            ):
                logger.warning(
                    f"{self.dataset_name}: Input dimension mismatch in "
                    f"{sample['input']['s1_path']}"
                )
                return False
            
            # Check label image    
            if not self.image_processor.validate_dimensions(
                sample['label']['s2_path'], height, width
            ):
                logger.warning(
                    f"{self.dataset_name}: Label dimension mismatch in "
                    f"{sample['label']['s2_path']}"
                )
                return False
            
            # Check temporal context images
            for ctx in sample['temporal_context']['s2_sequence']:
                if not self.image_processor.validate_dimensions(
                    ctx['path'], height, width
                ):
                    logger.warning(
                        f"{self.dataset_name}: Context dimension mismatch in {ctx['path']}"
                    )
                    return False
            
            return True
            
        except Exception as e:
            logger.error(
                f"{self.dataset_name}: Error validating dimensions for sample: {str(e)}"
            )
            return False

    def _compute_sample_patches(
        self,
        sample_idx: int,
        height: int,
        width: int
    ) -> List[PatchIndex]:
        """Compute patch indices for a single sample."""
        indices = []
        
        for y in range(0, height - self.patch_size + 1, self.stride):
            for x in range(0, width - self.patch_size + 1, self.stride):
                indices.append(PatchIndex(
                    sample_idx=sample_idx,
                    y=y,
                    x=x,
                    size=self.patch_size
                ))
                
        return indices

    def get_patch_coverage(self, height: int, width: int) -> float:
        """Calculate percentage of image covered by patches."""
        patch_area = self.patch_size * self.patch_size
        image_area = height * width
        
        num_patches_y = (height - self.patch_size + 1) // self.stride
        num_patches_x = (width - self.patch_size + 1) // self.stride
        total_patches = num_patches_x * num_patches_y
        
        covered_area = total_patches * patch_area
        return min(covered_area / image_area, 1.0)