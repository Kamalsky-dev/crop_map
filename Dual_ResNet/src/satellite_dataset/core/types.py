from dataclasses import dataclass
from typing import List, Dict, Optional, Any
from pathlib import Path

@dataclass
class ImageDimensions:
    """Represents the dimensions of an image."""
    height: int
    width: int

@dataclass
class TemporalContext:
    """Represents a temporal context image with its metadata."""
    path: Path
    time_delta: float
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class SampleMetadata:
    """Metadata for a single sample in the dataset."""
    input_path: Path
    label_path: Path
    context_paths: List[Path]
    temporal_contexts: List[TemporalContext]
    metadata: Optional[Dict[str, Any]] = None

@dataclass
class PatchIndex:
    """Represents the location of a patch within an image."""
    sample_idx: int
    y: int
    x: int
    size: int

@dataclass
class DatasetConfig:
    """Configuration for dataset creation."""
    json_path: Path
    patch_size: int
    stride: int
    split: str
    prefetch_size: int
    max_cache_memory_mb: int
    max_prefetch_threads: int
    dataset_name: str

class DatasetError(Exception):
    """Base class for dataset-related exceptions."""
    pass

class InvalidDimensionsError(DatasetError):
    """Raised when image dimensions don't match expected values."""
    pass

class PatchExtractionError(DatasetError):
    """Raised when patch extraction fails."""
    pass

class ImageLoadError(DatasetError):
    """Raised when image loading fails."""
    pass

class CacheError(DatasetError):
    """Raised when cache operations fail."""
    pass

# Constants
DEFAULT_PATCH_SIZE = 128
DEFAULT_STRIDE = 64
DEFAULT_PREFETCH_SIZE = 100
DEFAULT_CACHE_MEMORY_MB = 1024
DEFAULT_PREFETCH_THREADS = 4

MAX_RETRY_ATTEMPTS = 3
MEMORY_THRESHOLD = 90  # Percentage
PREFETCH_TIMEOUT = 30  # Seconds

# Type aliases for improved readability
ImageArray = Any  # numpy.ndarray
TensorDict = Dict[str, Any]  # torch.Tensor dictionary
PathLike = Any  # Union[str, Path]