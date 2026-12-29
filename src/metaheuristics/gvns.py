"""
General Variable Neighborhood Search (GVNS) for PCV.
Implements random shaking perturbations and GVNS metaheuristic loop.
"""

from typing import Callable, List, Tuple
import random
import numpy as np

from src.config import GVNS_ALPHA, GVNS_K_MAX, MAX_AVALIACOES
from src.cost import (
    AvaliadorCusto,
    LimiteAvaliacoesExcedido,
    MatrizCusto,
)
from src.local_search import busca_local_pipe_vnd, inversao, shift, swap
from src.metaheuristics.grasp import LRCAlpha, _construir_solucao_grasp


# ==============================================================================
# Buscas Locais / Perturbações Aleatórias (Shaking)
# ==============================================================================

# Versão aleatorizadas das BLs. Retornam um membro aleatório da vizinhaça.
# Usadas apenas para o shaking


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
    Aplica k vezes uma busca local perturbação sorteada aleatoriamente.
    Segue o Palopsitas, mas não parece pertubar muito (não parece ter muita intensificação)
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
    grafo_np: MatrizCusto,
    seed: int | None = None,
    alpha: float = GVNS_ALPHA,
    vertice_inicial: int = 1,
    k_max: int = GVNS_K_MAX,
    max_iter_sem_melhoria: int | None = None,
    n_avaliacoes: int = MAX_AVALIACOES,
    buscas_locais_perturbacao: List[Callable[[List[int]], List[int]]] | None = None,
    heuristicas_busca_local: List[Callable] | None = None,
    vnd: Callable = busca_local_pipe_vnd,
    solucao_inicial: List[int] | None = None,
    custo_inicial: float | None = None,
    avaliador: AvaliadorCusto | None = None,
    verbose: bool = False,
) -> Tuple[List[int], float]:
    """
    General Variable Neighborhood Search (GVNS).

    Quando solucao_inicial não é fornecida, constrói uma solução inicial via
    método guloso aleatorizado (LRCAlpha com alpha igual o GRASP clássico) e a refina com shaking + VND.
    Para ao atingir n_avaliacoes ou max_iter_sem_melhoria (se for especificado).
    Quando avaliador é fornecido, respeita o orçamento de avaliações compartilhado.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if buscas_locais_perturbacao is None:
        buscas_locais_perturbacao = [swap_random, shift_random, inversao_random]
    if heuristicas_busca_local is None:
        heuristicas_busca_local = [swap, shift, inversao]

    if avaliador is None:
        avaliador = AvaliadorCusto(grafo_np, max_avaliacoes=n_avaliacoes)

    if solucao_inicial is None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha deve estar em [0, 1]; recebido {alpha}")
        grafo_arr = np.asarray(avaliador.d)
        lrc = LRCAlpha(alpha=alpha)
        solucao_inicial, _ = _construir_solucao_grasp(
            grafo_arr,
            lrc,
            vertice_inicial=vertice_inicial,
        )

    if custo_inicial is None:
        try:
            custo_inicial = avaliador.calcular_custo(solucao_inicial)
        except LimiteAvaliacoesExcedido:
            return list(solucao_inicial), float("inf")

    melhor_caminho = list(solucao_inicial)
    melhor_custo = custo_inicial

    iter_idx = 0
    iter_sem_melhoria = 0
    while not avaliador.esgotado:
        if (
            max_iter_sem_melhoria is not None
            and iter_sem_melhoria >= max_iter_sem_melhoria
        ):
            if verbose:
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
                if verbose:
                    print("Estourou avaliações")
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

    return melhor_caminho, melhor_custo
