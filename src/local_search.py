"""
Local Search and Variable Neighborhood Descent (VND) algorithms for PCV.
"""

from typing import Callable, Dict, Generator, List, Tuple
import numpy as np
import pandas as pd

from src.cost import calcular_custo


# ==============================================================================
# Geradores de Vizinhança Determinísticos (utilizam yield)
# Sempre preservam o primeiro e último vértice do ciclo
# ==============================================================================


def shift(solucao: List[int]) -> Generator[List[int], None, None]:
    """
    Vizinhança Shift: move um vértice intermediário para outra posição no percurso.
    """
    for idx_vert_shift in range(1, len(solucao) - 1):
        for idx_destino_shift in range(2, len(solucao) - 1):
            solucao_cp = solucao[:]
            vert_shift = solucao_cp.pop(idx_vert_shift)
            solucao_cp.insert(idx_destino_shift, vert_shift)
            yield solucao_cp


def swap(solucao: List[int]) -> Generator[List[int], None, None]:
    """
    Vizinhança Swap: troca a posição de dois vértices intermediários.
    """
    for idx_vert_swap in range(1, len(solucao) - 1):
        for idx_destino_swap in range(2, len(solucao) - 1):
            solucao_cp = solucao[:]
            solucao_cp[idx_vert_swap], solucao_cp[idx_destino_swap] = (
                solucao_cp[idx_destino_swap],
                solucao_cp[idx_vert_swap],
            )
            yield solucao_cp


def inversao(solucao: List[int]) -> Generator[List[int], None, None]:
    """
    Vizinhança Inversão (2-opt like): inverte a ordem de um segmento intermediário.
    """
    for idx_inicio in range(1, len(solucao) - 1):
        for idx_fim in range(2, len(solucao) - 1):
            sublista = solucao[idx_inicio:idx_fim]
            yield solucao[:idx_inicio] + sublista[::-1] + solucao[idx_fim:]


# ==============================================================================
# Estratégias de Busca Local
# ==============================================================================


def busca_local_primeira_melhoria(
    solucao: List[int],
    custo_original: float,
    heuristica: Callable[[List[int]], Generator[List[int], None, None]],
    grafo_np: np.ndarray,
) -> Tuple[List[int], float]:
    """
    Executa busca local usando a estratégia de primeira melhoria (First Improvement).
    Para na primeira solução vizinha de menor custo e reinicia a busca a partir dela.
    """
    custo_atual = custo_original
    solucao_atual = solucao
    melhoria = True

    while melhoria:
        melhoria = False
        for nova_solucao in heuristica(solucao_atual):
            novo_custo = calcular_custo(nova_solucao, grafo_np)
            if novo_custo < custo_atual:
                solucao_atual = nova_solucao
                custo_atual = novo_custo
                melhoria = True
                break

    return solucao_atual, custo_atual


def busca_local_basic_vnd(
    solucao_inicial: List[int],
    custo_inicial: float,
    heuristicas_busca_local: List[Callable],
    grafo_np: np.ndarray,
) -> Tuple[List[int], float, Dict[str, int], int]:
    """
    Basic Variable Neighborhood Descent (Basic-VND).
    Explora sequencialmente uma lista de vizinhanças. Sempre que uma melhoria
    é encontrada, reinicia na primeira vizinhança (k = 0).
    """
    melhor_caminho = list(solucao_inicial)
    melhor_custo = custo_inicial

    execucoes_por_heuristica = {h.__name__: 0 for h in heuristicas_busca_local}
    num_reinicios_vnd = -1

    k = 0
    while k < len(heuristicas_busca_local):
        if k == 0:
            num_reinicios_vnd += 1

        heuristica = heuristicas_busca_local[k]
        execucoes_por_heuristica[heuristica.__name__] += 1

        solucao, custo_local = busca_local_primeira_melhoria(
            melhor_caminho, melhor_custo, heuristica, grafo_np
        )

        if custo_local < melhor_custo:
            melhor_caminho = solucao
            melhor_custo = custo_local
            k = 0  # reinicia o VND
        else:
            k += 1

    return melhor_caminho, melhor_custo, execucoes_por_heuristica, num_reinicios_vnd


def busca_local_pipe_vnd(
    solucao_inicial: List[int],
    custo_inicial: float,
    heuristicas_busca_local: List[Callable],
    grafo_np: np.ndarray,
) -> Tuple[List[int], float, Dict[str, int]]:
    """
    Pipe Variable Neighborhood Descent (Pipe-VND).
    Explora sequencialmente uma lista de vizinhanças: permanece na vizinhança
    atual enquanto houver melhoria e, ao atingir ótimo local nela, avança para
    a próxima vizinhança (k + 1) sem reiniciar em k = 0.
    """
    caminho_atual = list(solucao_inicial)
    custo_atual = custo_inicial
    execucoes_por_heuristica = {h.__name__: 0 for h in heuristicas_busca_local}

    for heuristica in heuristicas_busca_local:
        melhoria = True
        while melhoria:
            melhoria = False
            execucoes_por_heuristica[heuristica.__name__] += 1
            for nova_solucao in heuristica(caminho_atual):
                novo_custo = calcular_custo(nova_solucao, grafo_np)
                if novo_custo < custo_atual:
                    caminho_atual = nova_solucao
                    custo_atual = novo_custo
                    melhoria = True
                    break

    return caminho_atual, custo_atual, execucoes_por_heuristica, 0


# ==============================================================================
# Aplicação de Pipelines
# ==============================================================================


def aplicar_problema_pipe_vnd(
    grafo: pd.DataFrame,
    inicial: int,
    heuristica_construtiva: Callable,
    heuristicas_busca_local: List[Callable],
    grafo_np: np.ndarray | None = None,
    out: bool = False,
) -> Tuple[List[int], float, List[int], float, Dict[str, int]]:
    """
    Aplica heurística construtiva seguida de Busca Local com Pipe-VND
    (pipeline sequencial de buscas locais sem reinício completo para k = 0).
    """
    caminho, custo = heuristica_construtiva(grafo, inicial)
    caminho_inicial = list(caminho)
    custo_inicial = custo
    if grafo_np is None:
        grafo_np = grafo.to_numpy()

    if out:
        print(f"\nAplicando Heurística Construtiva: {heuristica_construtiva.__name__}")
        print(f"Caminho inicial: {caminho}")
        print(f"Custo inicial: {custo}")
        print("\nAplicando Busca Local com Pipe-VND:")

    melhor_caminho, melhor_custo, execucoes_por_heuristica, _ = busca_local_pipe_vnd(
        caminho_inicial, custo_inicial, heuristicas_busca_local, grafo_np
    )

    if out:
        print("Busca Local Pipe-VND Concluída!")
        print(f"Custo Final: {melhor_custo}")

    return (
        melhor_caminho,
        melhor_custo,
        caminho_inicial,
        custo_inicial,
        execucoes_por_heuristica,
    )


def aplicar_problema_basic_vnd(
    grafo: pd.DataFrame,
    inicial: int,
    heuristica_construtiva: Callable,
    heuristicas_busca_local: List[Callable],
    out: bool = True,
) -> Tuple[List[int], float, List[int], float, Dict[str, int], int]:
    """
    Aplica heurística construtiva seguida de Busca Local com Basic-VND.
    """
    caminho, custo = heuristica_construtiva(grafo, inicial)
    caminho_inicial = list(caminho)
    custo_inicial = custo
    grafo_np = grafo.to_numpy()

    if out:
        print(f"\nAplicando Heurística Construtiva: {heuristica_construtiva.__name__}")
        print(f"Caminho inicial: {caminho}")
        print(f"Custo inicial: {custo}")
        print("\nAplicando Busca Local com Basic-VND (Modo Encapsulado):")

    melhor_caminho, melhor_custo, execucoes_por_heuristica, num_reinicios_vnd = (
        busca_local_basic_vnd(
            caminho_inicial, custo_inicial, heuristicas_busca_local, grafo_np
        )
    )

    if out:
        print("Busca Local Basic-VND Concluída!")
        print(f"Custo Final: {melhor_custo}")

    return (
        melhor_caminho,
        melhor_custo,
        caminho_inicial,
        custo_inicial,
        execucoes_por_heuristica,
        num_reinicios_vnd,
    )
