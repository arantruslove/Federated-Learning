import os
import random
import numpy as np
import torch


def set_seed(seed: int):
    """
    Set random seeds and configure deterministic behavior for reproducibility.

    This function sets seeds for Python, NumPy, and PyTorch (CPU and CUDA),
    and configures PyTorch/CuDNN for deterministic computation.

    Args:
        seed (int): The random seed to use.

    Returns:
        None
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Configure CuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Enable strict determinism (PyTorch 1.7+)
    torch.use_deterministic_algorithms(True)
