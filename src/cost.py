"""
Evaluation and cost calculation functions for TSP solutions.
"""

from typing import List
import numpy as np
import pandas as pd


def calcular_custo(solucao: List[int], grafo_np: np.ndarray) -> float:
    """
    Optimized cost calculation using a NumPy 2D array.
    Automatically accounts for the presence of a leading label column if present.
    """
    if len(solucao) <= 1:
        return 0.0

    # Guard in case the first non-distance column has not been stripped
    if grafo_np.shape[1] == grafo_np.shape[0] + 1:
        grafo_limpo = grafo_np[:, 1:]
    else:
        grafo_limpo = grafo_np

    custo = 0.0
    for prox in range(1, len(solucao)):
        v1 = solucao[prox - 1] - 1
        v2 = solucao[prox] - 1
        custo += grafo_limpo[v1, v2]
    return float(custo)
