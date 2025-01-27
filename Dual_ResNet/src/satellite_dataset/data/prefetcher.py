import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, Future
from typing import Dict, List, Tuple, Optional
import psutil
from tqdm import tqdm

from satellite_dataset.processing.image_processor import ImageProcessor

logger = logging.getLogger(__name__)

class ImagePrefetcher:
    """Handles background prefetching of frequently used images."""
    
    def __init__(
        self,
        image_processor: ImageProcessor,
        prefetch_size: int = 50,
        max_threads: int = 2,
        memory_threshold: int = 90,
        dataset_name: str = "unnamed"
    ):
        self.image_processor = image_processor
        self.prefetch_size = prefetch_size
        self.max_threads = max_threads
        self.memory_threshold = memory_threshold
        self.dataset_name = dataset_name
        
        self.executor = ThreadPoolExecutor(max_workers=max_threads)
        self.prefetch_completed = threading.Event()
        self.prefetch_error: Optional[Exception] = None

    def start_prefetch(self, image_frequencies: Dict[str, int]) -> None:
        """Start background prefetching of most frequently used images.
        
        Args:
            image_frequencies: Dictionary mapping image paths to frequency counts
        """
        def prefetch_worker():
            try:
                # Get most common images
                most_common = sorted(
                    image_frequencies.items(), 
                    key=lambda x: x[1],
                    reverse=True
                )[:self.prefetch_size]
                
                # Setup progress tracking
                pbar = tqdm(
                    most_common, 
                    desc=f"Prefetching {self.dataset_name} images",
                    unit="img", 
                    position=0, 
                    leave=True
                )
                futures = []
                
                # Submit prefetch tasks
                for path, _ in pbar:
                    if self._check_memory():
                        futures.append(self._submit_prefetch_task(path))
                        pbar.set_postfix({
                            'memory': f'{psutil.virtual_memory().percent:.1f}%'
                        })
                    else:
                        logger.warning(
                            f"{self.dataset_name}: High memory usage, pausing prefetch"
                        )
                        time.sleep(1)
                
                # Process results
                completed, failed = self._process_futures(futures)
                logger.info(
                    f"{self.dataset_name}: Prefetch completed. "
                    f"Loaded: {completed}, Failed: {failed}"
                )
                
            except Exception as e:
                self.prefetch_error = e
                logger.error(f"{self.dataset_name}: Prefetch error: {str(e)}")
            finally:
                self.prefetch_completed.set()
                if 'pbar' in locals():
                    pbar.close()

        self.executor.submit(prefetch_worker)
        
    def get(self, path: str) -> any:
        """Get an image from the processor.
        
        Args:
            path: Path to the image file
            
        Returns:
            Processed image
        """
        return self.image_processor.load_image(path, self.dataset_name)
    def wait_for_completion(self, timeout: int = 30) -> bool:
        """Wait for prefetch completion with timeout.
        
        Args:
            timeout: Maximum time to wait in seconds
            
        Returns:
            True if prefetch completed, False if timed out
            
        Raises:
            Exception: If prefetch error occurred
        """
        completed = self.prefetch_completed.wait(timeout=timeout)
        
        if self.prefetch_error:
            raise self.prefetch_error
            
        return completed

    def shutdown(self) -> None:
        """Shutdown the prefetcher and cleanup resources."""
        self.executor.shutdown(wait=False)

    def _check_memory(self) -> bool:
        """Check if system has enough available memory.
        
        Returns:
            True if memory usage is below threshold, False otherwise
        """
        return psutil.virtual_memory().percent < self.memory_threshold

    def _submit_prefetch_task(self, path: str) -> Future:
        """Submit a single prefetch task.
        
        Args:
            path: Path to image file
            
        Returns:
            Future for the prefetch task
        """
        return self.executor.submit(
            self.image_processor.load_image,
            path,
            self.dataset_name
        )

    def _process_futures(self, futures: List[Future]) -> Tuple[int, int]:
        """Process futures and return completion statistics.
        
        Args:
            futures: List of futures to process
            
        Returns:
            Tuple of (completed_count, failed_count)
        """
        completed, failed = 0, 0
        for future in futures:
            try:
                future.result(timeout=30)
                completed += 1
            except Exception as e:
                failed += 1
                logger.error(f"{self.dataset_name}: Prefetch task failed: {str(e)}")
        return completed, failed