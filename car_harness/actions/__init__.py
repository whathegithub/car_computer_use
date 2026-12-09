"""Stage 3: Action batching (`car_batch`) and local zoom (`car_zoom`)."""

from .batch import BatchResult, BatchStepOutcome, execute_batch
from .zoom import ZoomRegistry, ZoomView, crop_and_zoom

__all__ = [
    "BatchResult",
    "BatchStepOutcome",
    "ZoomRegistry",
    "ZoomView",
    "crop_and_zoom",
    "execute_batch",
]
