"""Stage 5: Diagnostic slice evaluation tasks and ablation benchmark."""

from .benchmark import AblationRow, run_ablation_benchmark
from .tasks import CarEvalTask, build_diagnostic_tasks

__all__ = [
    "AblationRow",
    "CarEvalTask",
    "build_diagnostic_tasks",
    "run_ablation_benchmark",
]
