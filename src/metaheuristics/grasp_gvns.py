"""
Hybrid GRASP + GVNS metaheuristic for PCV.
Constructs initial solutions via classical alpha-RCL GRASP and refines each
with GVNS under a shared evaluation budget (default 1,000,000 evaluations).
"""

from typing import Callable, List, Tuple
import random
import numpy as np

from src.config import (
    GRASP_ALPHA_CLASSIC,
    GVNS_K_MAX,
    GVNS_MAX_ITER_SEM_MELHORIA,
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
    alpha: float = GRASP_ALPHA_CLASSIC,
    vertice_inicial: int = 1,
    k_max: int = GVNS_K_MAX,
    max_iter_sem_melhoria: int = GVNS_MAX_ITER_SEM_MELHORIA,
    n_avaliacoes: int = MAX_AVALIACOES,
    buscas_locais_perturbacao: List[Callable[[List[int]], List[int]]] | None = None,
    heuristicas_busca_local: List[Callable] | None = None,
    vnd: Callable = busca_local_pipe_vnd,
    verbose: bool = False,
) -> Tuple[List[int], float]:
    """
    Híbrido Multi-start GRASP + GVNS.

    A cada iteração externa:
    1. Constrói uma solução inicial via GRASP clássico (LRCAlpha com `alpha`).
    2. Refina essa solução com GVNS até `max_iter` iterações internas
       ou até esgotar o orçamento global de `n_avaliacoes` (padrão 1.000.000).
    3. Atualiza a melhor solução global encontrada.
    """
    print("Executando GRASP GVNS")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha deve estar em [0, 1]; recebido {alpha}")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if buscas_locais_perturbacao is None:
        buscas_locais_perturbacao = [swap_random, shift_random, inversao_random]
    if heuristicas_busca_local is None:
        heuristicas_busca_local = [swap, shift, inversao]

    avaliador = AvaliadorCusto(grafo_np, max_avaliacoes=n_avaliacoes)
    grafo_arr = np.asarray(avaliador.d)
    lrc = LRCAlpha(alpha=alpha)

    melhor_caminho: List[int] = []
    melhor_custo = float("inf")
    iter_grasp = 0

    while not avaliador.esgotado:
        solucao_grasp, _ = _construir_solucao_grasp(
            grafo_arr,
            lrc,
            vertice_inicial=vertice_inicial,
        )
        try:
            custo_grasp = avaliador.calcular_custo(solucao_grasp)
        except LimiteAvaliacoesExcedido:
            break

        if custo_grasp < melhor_custo - 1e-9:
            melhor_caminho = list(solucao_grasp)
            melhor_custo = custo_grasp

        print(f"Avaliador antes do GVNS: {avaliador.avaliacoes}")
        solucao_gvns, custo_gvns = gvns(
            solucao_inicial=solucao_grasp,
            custo_inicial=custo_grasp,
            buscas_locais_perturbacao=buscas_locais_perturbacao,
            heuristicas_busca_local=heuristicas_busca_local,
            vnd=vnd,
            grafo_np=grafo_np,
            seed=None,
            k_max=k_max,
            # max_iter_sem_melhoria=max_iter_sem_melhoria,
            avaliador=avaliador,
            verbose=False,
        )

        if custo_gvns < melhor_custo - 1e-9:
            melhor_caminho = list(solucao_gvns)
            melhor_custo = custo_gvns

        print(f"Avaliador depois do GVNS: {avaliador.avaliacoes}")

        iter_grasp += 1
        if verbose:
            print(
                f"GRASP-GVNS iter {iter_grasp} | "
                f"Melhor: {melhor_custo:.2f} | "
                f"Avaliações: {avaliador.avaliacoes}/{n_avaliacoes}"
            )

    return melhor_caminho, melhor_custo
