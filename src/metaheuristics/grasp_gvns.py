"""
Hybrid Multi-start GRASP + GVNS metaheuristic for PCV.
Constructs initial solutions via classical alpha-RCL GRASP and refines each
with GVNS under a per-restart evaluation budget (remaining budget divided by
remaining restarts) and `max_iter_sem_melhoria` as an additional stop criterion.
"""

from typing import Callable, List, Tuple
import random
import numpy as np

from src.config import (
    GRASP_GVNS_ALPHA,
    GRASP_GVNS_K_MAX,
    GRASP_GVNS_MAX_ITER_SEM_MELHORIA,
    GRASP_GVNS_N_REINICIOS,
    MAX_AVALIACOES,
)
from src.cost import AvaliadorCusto, LimiteAvaliacoesExcedido, MatrizCusto
from src.local_search import busca_local_pipe_vnd, inversao, shift, swap
from src.metaheuristics.grasp import LRCAlpha, _construir_solucao_grasp
from src.metaheuristics.gvns import (
    gvns,
    inversao_random,
    shift_random,
    swap_random,
)


def grasp_gvns(
    grafo_np: MatrizCusto,
    seed: int | None = None,
    alpha: float = GRASP_GVNS_ALPHA,
    vertice_inicial: int = 1,
    k_max: int = GRASP_GVNS_K_MAX,
    n_reinicios: int = GRASP_GVNS_N_REINICIOS,
    max_iter_sem_melhoria: int | None = GRASP_GVNS_MAX_ITER_SEM_MELHORIA,
    n_avaliacoes: int = MAX_AVALIACOES,
    buscas_locais_perturbacao: List[Callable[[List[int]], List[int]]] | None = None,
    heuristicas_busca_local: List[Callable] | None = None,
    vnd: Callable = busca_local_pipe_vnd,
    verbose: bool = False,
) -> Tuple[List[int], float]:
    """
    Híbrido Multi-start GRASP + GVNS.

    A cada iteração externa (até `n_reinicios` reinícios):
    1. Constrói uma solução inicial via GRASP clássico (LRCAlpha com `alpha`).
    2. Calcula o orçamento da chamada atual do GVNS como
       `(n_avaliacoes - avaliacoes_usadas) // reinicios_restantes`.
    3. Refina a solução com GVNS limitado por esse orçamento e, adicionalmente,
       por `max_iter_sem_melhoria` iterações sem melhoria.
    4. Atualiza a melhor solução global encontrada.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha deve estar em [0, 1]; recebido {alpha}")
    if n_reinicios <= 0:
        raise ValueError(
            f"n_reinicios deve ser um inteiro positivo; recebido {n_reinicios}"
        )
    if max_iter_sem_melhoria is not None and max_iter_sem_melhoria <= 0:
        raise ValueError(
            "max_iter_sem_melhoria deve ser um inteiro positivo ou None; "
            f"recebido {max_iter_sem_melhoria}"
        )

    if verbose:
        print("Executando GRASP + GVNS (Multi-start)")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if buscas_locais_perturbacao is None:
        buscas_locais_perturbacao = [swap_random, shift_random, inversao_random]
    if heuristicas_busca_local is None:
        heuristicas_busca_local = [swap, shift, inversao]

    avaliador_global = AvaliadorCusto(grafo_np, max_avaliacoes=n_avaliacoes)
    grafo_arr = np.asarray(avaliador_global.d)
    lrc = LRCAlpha(alpha=alpha)

    melhor_caminho: List[int] = []
    melhor_custo = float("inf")

    for iter_grasp in range(n_reinicios):
        if avaliador_global.esgotado:
            break

        solucao_grasp, _ = _construir_solucao_grasp(
            grafo_arr,
            lrc,
            vertice_inicial=vertice_inicial,
        )
        try:
            custo_grasp = avaliador_global.calcular_custo(solucao_grasp)
        except LimiteAvaliacoesExcedido:
            break

        if custo_grasp < melhor_custo - 1e-9:
            melhor_caminho = list(solucao_grasp)
            melhor_custo = custo_grasp

        reinicios_restantes = n_reinicios - iter_grasp
        orcamento_restante = n_avaliacoes - avaliador_global.avaliacoes
        if orcamento_restante <= 0:
            break

        orcamento_gvns = max(1, orcamento_restante // reinicios_restantes)
        avaliador_local = AvaliadorCusto(grafo_np, max_avaliacoes=orcamento_gvns)
        avaliador_local.d = avaliador_global.d

        solucao_gvns, custo_gvns = gvns(
            grafo_np=grafo_np,
            seed=None,
            k_max=k_max,
            max_iter_sem_melhoria=max_iter_sem_melhoria,
            buscas_locais_perturbacao=buscas_locais_perturbacao,
            heuristicas_busca_local=heuristicas_busca_local,
            vnd=vnd,
            solucao_inicial=solucao_grasp,
            custo_inicial=custo_grasp,
            avaliador=avaliador_local,
            verbose=False,
        )
        avaliador_global.avaliacoes += avaliador_local.avaliacoes

        if custo_gvns < melhor_custo - 1e-9:
            melhor_caminho = list(solucao_gvns)
            melhor_custo = custo_gvns

        if verbose:
            print(
                f"GRASP-GVNS reinício {iter_grasp + 1}/{n_reinicios} | "
                f"Orçamento GVNS: {orcamento_gvns} (usado: {avaliador_local.avaliacoes}) | "
                f"Melhor: {melhor_custo:.2f} | "
                f"Avaliações totais: {avaliador_global.avaliacoes}/{n_avaliacoes}"
            )

    return melhor_caminho, melhor_custo
