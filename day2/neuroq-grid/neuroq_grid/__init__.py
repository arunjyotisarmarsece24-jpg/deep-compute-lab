"""NeuroQ-Grid: Neuromorphic-Quantum Autonomous Co-Processor for Clean Power Grids."""

import torch

# Small statevectors & SNN reservoirs execute faster with 1 CPU thread (avoids OpenMP spinlocks)
torch.set_num_threads(1)

__version__ = "1.0.0"
__author__ = "Arunjyoti Sarma"
