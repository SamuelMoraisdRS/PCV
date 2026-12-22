"""
General Variable Neighborhood Search (GVNS) for PCV.
Implements random shaking perturbations and GVNS metaheuristic loop.
"""

from typing import Callable, List, Tuple
import random
import numpy as np

from src.config import MAX_AVALIACOES
from src.cost import (
    AvaliadorCusto,
    LimiteAvaliacoesExcedido,
    MatrizCusto,
    calcular_custo,
    preparar_matriz_custo,
)
from src.local_search import busca_local_basic_vnd


# ==============================================================================
# Buscas Locais / Perturbações Aleatórias (Shaking)
# ==============================================================================


def shift_random(solucao: List[int]) -> List[int]:
    """
    Perturbação Shift Aleatória: move um vértice aleatório para outra posição aleatória.
    """
    n = len(solucao)
    idx1 = random.randint(1, n - 2)
    idx2 = random.randint(1, n - 2)
    while idx1 == idx2:
        idx2 = random.randint(1, n - 2)
    solucao_cp = solucao[:]
    vert = solucao_cp.pop(idx1)
    solucao_cp.insert(idx2, vert)
    return solucao_cp


def swap_random(solucao: List[int]) -> List[int]:
    """
    Perturbação Swap Aleatória: troca dois vértices aleatórios de posição.
    """
    n = len(solucao)
    idx1 = random.randint(1, n - 2)
    idx2 = random.randint(1, n - 2)
    while idx1 == idx2:
        idx2 = random.randint(1, n - 2)
    solucao_cp = solucao[:]
    solucao_cp[idx1], solucao_cp[idx2] = solucao_cp[idx2], solucao_cp[idx1]
    return solucao_cp


def inversao_random(solucao: List[int]) -> List[int]:
    """
    Perturbação Inversão Aleatória: inverte um segmento aleatório entre índices não adjacentes.
    """
    n = len(solucao)
    idx1 = random.randint(1, n - 3)
    idx2 = random.randint(idx1 + 2, n - 1)
    return solucao[:idx1] + solucao[idx1:idx2][::-1] + solucao[idx2:]


def intensified_shaking(
    solucao_inicial: List[int],
    buscas_locais: List[Callable[[List[int]], List[int]]],
    k: int,
) -> List[int]:
    """
    Aplica k vezes uma busca local / perturbação sorteada aleatoriamente.
    """
    solucao_atual = solucao_inicial
    busca_local = random.choice(buscas_locais)
    for _ in range(k):
        solucao_atual = busca_local(solucao_atual)
    return solucao_atual


# ==============================================================================
# Metaheurística GVNS Principal
# ==============================================================================


def gvns(
    solucao_inicial: List[int],
    custo_inicial: float,
    buscas_locais_perturbacao: List[Callable[[List[int]], List[int]]],
    heuristicas_busca_local: List[Callable],
    vnd,
    grafo_np: MatrizCusto,
    seed: int | None = None,
    k_max: int = 3,
    max_iter_sem_melhoria: int | None = None,
    n_avaliacoes: int = MAX_AVALIACOES,
    avaliador: AvaliadorCusto | None = None,
    verbose: bool = True,
) -> Tuple[List[int], float]:
    """
    General Variable Neighborhood Search (GVNS).
    Combina perturbação aleatória (shaking) com busca local via VND.
    Para ao atingir n_avaliacoes ou max_iter_sem_melhoria (quando especificado).
    Recebe VND como parametro. Quando `avaliador` é fornecido, respeita o
    orçamento de avaliações compartilhado.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    melhor_caminho = list(solucao_inicial)
    melhor_custo = custo_inicial
    if avaliador is None:
        avaliador = AvaliadorCusto(grafo_np, max_avaliacoes=n_avaliacoes)
    grafo_d = avaliador.d if avaliador is not None else preparar_matriz_custo(grafo_np)

    iter_idx = 0
    iter_sem_melhoria = 0
    while not avaliador.esgotado:
        if (
            max_iter_sem_melhoria is not None
            and iter_sem_melhoria >= max_iter_sem_melhoria
        ):
            print("Break da melhoria")
            break

        melhorou_iteracao = False
        k = 1
        while k <= k_max and not avaliador.esgotado:
            solucao_p = list(melhor_caminho)
            solucao_p = intensified_shaking(solucao_p, buscas_locais_perturbacao, k)
            try:
                custo_p = avaliador.calcular_custo(solucao_p)
            except LimiteAvaliacoesExcedido:
                print("Estorou avaliações")
                break

            solucao_vizinha, custo_vizinho, _, _ = vnd(
                solucao_p,
                custo_p,
                heuristicas_busca_local,
                avaliador.d,
                avaliador=avaliador,
            )

            if custo_vizinho < melhor_custo - 1e-9:
                melhor_caminho = list(solucao_vizinha)
                melhor_custo = custo_vizinho
                k = 1
                melhorou_iteracao = True
            else:
                k += 1

        if melhorou_iteracao:
            iter_sem_melhoria = 0
        else:
            iter_sem_melhoria += 1
        iter_idx += 1

    # print(f"Iteracoes: {iter_idx}")
    # print(f"Esgotou: {avaliador.esgotado}")
    # print(f"Avaliacoes: {avaliador.avaliacoes}")
    return melhor_caminho, melhor_custo
