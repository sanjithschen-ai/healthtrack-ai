"""Report the Python, library and GPU environment.

Usage (from the project root):
    python -m ml.src.check_env
"""

from __future__ import annotations

import importlib
import logging
import platform

from ml.src.utils import setup_logging

logger = logging.getLogger(__name__)

PACKAGES: tuple[str, ...] = (
    "numpy", "pandas", "pyarrow", "scipy", "sklearn", "lightgbm",
    "optuna", "joblib", "kagglehub", "matplotlib", "seaborn", "pytest",
)


def report_packages() -> None:
    """Log the installed version of each required package."""
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            logger.info("%-12s %s", name, getattr(module, "__version__", "unknown"))
        except ImportError as exc:
            logger.error("%-12s IMPORT FAILED: %s", name, exc)


def report_torch() -> None:
    """Log PyTorch/CUDA details and run a tiny GPU matmul as a smoke test."""
    try:
        import torch
    except ImportError:
        logger.error("torch        NOT INSTALLED (see requirements.txt header)")
        return

    logger.info("torch        %s (CUDA build: %s)", torch.__version__, torch.version.cuda)
    if not torch.cuda.is_available():
        logger.warning("CUDA not available - MLP training will fall back to CPU")
        return

    name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info("GPU          %s | sm_%d%d | %.1f GB", name, *capability, total_gb)
    arch = f"sm_{capability[0]}{capability[1]}"
    if arch not in torch.cuda.get_arch_list():
        logger.error("This torch build lacks %s kernels; install a newer CUDA build", arch)
        return
    x = torch.randn(1024, 1024, device="cuda")
    _ = (x @ x).sum().item()
    logger.info("GPU smoke test passed")


def main() -> None:
    setup_logging()
    logger.info("Python       %s on %s", platform.python_version(), platform.platform())
    report_packages()
    report_torch()


if __name__ == "__main__":
    main()
