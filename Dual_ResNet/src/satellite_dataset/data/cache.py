from collections import OrderedDict
from multiprocessing import Lock
from typing import Any, Optional

class LRUCache:
    """Thread-safe LRU Cache with memory limit for array data.
    
    Attributes:
        max_memory: Maximum memory in bytes that the cache can use
        current_memory: Current memory usage in bytes
        cache: OrderedDict storing the cached items
        lock: Thread lock for ensuring thread safety
    """
    
    def __init__(self, max_memory_mb: int = 1024):
        """Initialize LRU Cache.
        
        Args:
            max_memory_mb: Maximum memory in megabytes that the cache can use
        """
        self.max_memory = max_memory_mb * 1024 * 1024  # Convert to bytes
        self.current_memory = 0
        self.cache = OrderedDict()
        self.lock = Lock()

    def get(self, key: str) -> Optional[Any]:
        """Retrieve item from cache and move it to end (most recently used).
        
        Args:
            key: Cache key to retrieve
            
        Returns:
            Cached value if found, None otherwise
        """
        with self.lock:
            if key in self.cache:
                # Move to end (most recently used)
                value = self.cache.pop(key)
                self.cache[key] = value
                return value
            return None

    def put(self, key: str, value: Any) -> None:
        """Add item to cache, removing least recently used items if necessary.
        
        Args:
            key: Cache key
            value: Value to cache
        """
        with self.lock:
            # Remove existing entry if present
            if key in self.cache:
                self.current_memory -= self._get_size(self.cache[key])
                self.cache.pop(key)

            # Calculate size of new item
            new_size = self._get_size(value)

            # Remove least recently used items until we have space
            while self.current_memory + new_size > self.max_memory and self.cache:
                _, removed_value = self.cache.popitem(last=False)
                self.current_memory -= self._get_size(removed_value)

            # Add new item
            self.cache[key] = value
            self.current_memory += new_size

    def _get_size(self, arr: Any) -> int:
        """Get size in bytes of cached item.
        
        Args:
            arr: Array or object to get size of
            
        Returns:
            Size in bytes
        """
        return arr.nbytes if hasattr(arr, 'nbytes') else 0