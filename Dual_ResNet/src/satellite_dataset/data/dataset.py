import logging
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
import numpy as np
# Constants
DEFAULT_PATCH_SIZE = 256
DEFAULT_STRIDE = 128
DEFAULT_PREFETCH_SIZE = 16
DEFAULT_CACHE_MEMORY_MB = 4096
DEFAULT_PREFETCH_THREADS = 2

class SatelliteDataset:
    """Dataset class for satellite image pairs."""
    
    def __init__(self,
                 json_path: str,
                 patch_size: int = DEFAULT_PATCH_SIZE,
                 stride: int = DEFAULT_STRIDE,
                 split: str = "train",
                 prefetch_size: int = DEFAULT_PREFETCH_SIZE,
                 max_cache_memory_mb: int = DEFAULT_CACHE_MEMORY_MB,
                 max_prefetch_threads: int = DEFAULT_PREFETCH_THREADS,
                 dataset_name: str = "dataset"):
        """Initialize dataset."""
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"{dataset_name}: Loading dataset metadata from {json_path}")
        
        # Store configuration
        self.patch_size = patch_size
        self.stride = stride
        self.prefetch_size = prefetch_size
        self.max_cache_memory_mb = max_cache_memory_mb
        self.max_prefetch_threads = max_prefetch_threads
        self.dataset_name = dataset_name
        
        # Load and validate JSON
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
                
            if "samples" not in data:
                raise ValueError("JSON must contain 'samples' key")
                
            # Process samples
            self._process_samples(data["samples"], split)
            
        except Exception as e:
            self.logger.error(f"Failed to load dataset: {str(e)}")
            raise
            
    def _process_samples(self, samples: List[Dict], split: str) -> None:
        """Process and validate samples from JSON data."""
        self.image_paths = []
        self.valid_samples = []
        
        for sample_idx, sample in enumerate(samples):
            if sample.get("split") != split:
                continue
                
            try:
                # Log the sample we're processing
                self.logger.debug(f"Processing sample {sample_idx} with ID: {sample.get('sample_id', 'unknown')}")
                
                # Verify and log temporal context
                if "temporal_context" not in sample:
                    self.logger.warning(f"Sample {sample_idx} missing temporal_context key")
                    continue
                    
                if "s2_sequence" not in sample["temporal_context"]:
                    self.logger.warning(f"Sample {sample_idx} missing s2_sequence in temporal_context")
                    continue
                    
                # Log temporal context details
                sequence_length = len(sample["temporal_context"]["s2_sequence"])
                self.logger.debug(f"Sample {sample_idx} has {sequence_length} temporal context frames")

                # Extract required paths
                s1_path = sample["input"]["s1_path"]
                s2_path = sample["label"]["s2_path"]
                
                # Validate paths exist
                if not Path(s1_path).exists():
                    self.logger.warning(f"Sample {sample_idx}: S1 file missing: {s1_path}")
                    continue
                if not Path(s2_path).exists():
                    self.logger.warning(f"Sample {sample_idx}: S2 file missing: {s2_path}")
                    continue
                
                # Validate temporal context paths
                valid_temporal = True
                for ctx_idx, ctx in enumerate(sample["temporal_context"]["s2_sequence"]):
                    if "path" not in ctx:
                        self.logger.warning(f"Sample {sample_idx}: Missing path in temporal context frame {ctx_idx}")
                        valid_temporal = False
                        break
                    if not Path(ctx["path"]).exists():
                        self.logger.warning(f"Sample {sample_idx}: Missing temporal context file: {ctx['path']}")
                        valid_temporal = False
                        break
                
                if not valid_temporal:
                    continue
                
                # Store paths and metadata
                self.image_paths.extend([s1_path, s2_path])
                # Add temporal context paths
                self.image_paths.extend([ctx["path"] for ctx in sample["temporal_context"]["s2_sequence"]])
                
                self.valid_samples.append({
                    "input_path": s1_path,
                    "label_path": s2_path,
                    "temporal_context": sample["temporal_context"],  # Store the entire temporal context
                    "metadata": {
                        "sample_id": sample["sample_id"],
                        "s1_date": sample["input"]["s1_date"],
                        "s2_date": sample["label"]["s2_date"],
                        "time_delta": sample["label"]["time_delta"]
                    }
                })
                
            except KeyError as e:
                self.logger.warning(f"Sample {sample_idx} missing required key: {str(e)}")
                continue
            except Exception as e:
                self.logger.warning(f"Error processing sample {sample_idx}: {str(e)}")
                continue
                    
        self.logger.info(f"{self.dataset_name}: Loaded {len(self.valid_samples)} valid samples")
        if len(self.valid_samples) == 0:
            self.logger.error(f"{self.dataset_name}: No valid samples found!")
        
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.valid_samples[idx]
        fixed_sequence_length = 6  # Or whatever your desired length is
        
        try:
            # Load main images
            s1_image = self.prefetcher.get(sample["input_path"]).astype(np.float32)
            s2_label = self.prefetcher.get(sample["label_path"]).astype(np.float32)
            
            # Load temporal context sequence
            temporal_frames = []
            valid_mask = []  # Track which frames are real vs padded

            # First collect all valid frames with time delta
            for ctx in sample["temporal_context"]["s2_sequence"]:
                ctx_image = self.prefetcher.get(ctx["path"]).astype(np.float32)
                time_delta = float(ctx["time_delta"])
                
                # Add time delta as channel
                time_channel = np.full((1,) + ctx_image.shape[1:], time_delta, dtype=np.float32)
                ctx_with_time = np.concatenate([ctx_image, time_channel], axis=0)
                
                temporal_frames.append(ctx_with_time)
                valid_mask.append(1)  # 1 indicates valid frame

            # Handle padding if needed
            current_length = len(temporal_frames)
            
            if current_length < fixed_sequence_length:
                # Create padding frame with same shape as other frames
                padding_shape = temporal_frames[0].shape
                padding_frame = np.zeros(padding_shape, dtype=np.float32)
                
                # Add padding frames
                for _ in range(fixed_sequence_length - current_length):
                    temporal_frames.append(padding_frame.copy())
                    valid_mask.append(0)  # 0 indicates padded frame
                    
            elif current_length > fixed_sequence_length:
                # Truncate sequences that are too long
                temporal_frames = temporal_frames[:fixed_sequence_length]
                valid_mask = valid_mask[:fixed_sequence_length]
            
            # Stack frames after padding/truncating
            temporal_context = np.stack(temporal_frames)
            temporal_mask = np.array(valid_mask, dtype=bool)

            return {
                "s1_input": s1_image,
                "s2_label": s2_label,
                "temporal_context": temporal_context,
                "temporal_mask": temporal_mask,
                "metadata": sample["metadata"]
            }
        except Exception as e:
            self.logger.error(f"Error loading sample {idx}: {str(e)}")
            self.logger.error(f"Sample data: {sample}")
            raise
        
    def __len__(self) -> int:
        """Return number of samples."""
        return len(self.valid_samples)
        
    def worker_init_fn(self, worker_id: int) -> None:
        """Initialize worker-specific resources."""
        from .prefetcher import ImagePrefetcher
        from satellite_dataset.processing.image_processor import ImageProcessor
        
        # Create image processor
        image_processor = ImageProcessor(
            cache_size_mb=self.max_cache_memory_mb,
            max_retries=3,
            retry_delay=0.1
        )
        
        # Initialize prefetcher
        self.prefetcher = ImagePrefetcher(
            image_processor=image_processor,
            prefetch_size=self.prefetch_size,
            max_threads=self.max_prefetch_threads,
            memory_threshold=90,
            dataset_name=f"{self.dataset_name}_worker{worker_id}"
        )
        
        # Calculate image frequencies for prefetching
        image_frequencies = {}
        for sample in self.valid_samples:
            image_frequencies[sample["input_path"]] = image_frequencies.get(sample["input_path"], 0) + 1
            image_frequencies[sample["label_path"]] = image_frequencies.get(sample["label_path"], 0) + 1
        
        # Start prefetching
        self.prefetcher.start_prefetch(image_frequencies)
    
    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, 'prefetcher') and self.prefetcher is not None:
            self.prefetcher.shutdown()