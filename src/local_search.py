"""
Local Search and Variable Neighborhood Descent (VND) algorithms for PCV.
"""

from typing import Callable, Dict, Generator, List, Tuple
import numpy as np
import pandas as pd

from src.cost import (
    AvaliadorCusto,
    LimiteAvaliacoesExcedido,
    MatrizCusto,
    calcular_custo,
    preparar_matriz_custo,
)

# Limiar para calcular a diferença incremental
_EPS = 1e-9


# ==============================================================================
# Geradores de Vizinhança Determinísticos (utilizam yield)
# Sempre preservam o primeiro e último vértice do ciclo
# ==============================================================================


def shift(solucao: List[int]) -> Generator[List[int], None, None]:
    """
    Vizinhança Shift: move um vértice intermediário para outra posição no percurso.
    """
    for idx_vert_shift in range(1, len(solucao) - 1):
        for idx_destino_shift in range(1, len(solucao) - 1):
            if idx_destino_shift == idx_vert_shift:
                continue
            solucao_cp = solucao[:]
            vert_shift = solucao_cp.pop(idx_vert_shift)
            solucao_cp.insert(idx_destino_shift, vert_shift)
            yield solucao_cp


def swap(solucao: List[int]) -> Generator[List[int], None, None]:
    """
    Vizinhança Swap: troca a posição de dois vértices intermediários.
    """
    for idx_vert_swap in range(1, len(solucao) - 2):
        for idx_destino_swap in range(idx_vert_swap + 1, len(solucao) - 1):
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
    for idx_inicio in range(1, len(solucao) - 2):
        for idx_fim in range(idx_inicio + 2, len(solucao)):
            sublista = solucao[idx_inicio:idx_fim]
            yield solucao[:idx_inicio] + sublista[::-1] + solucao[idx_fim:]


# ==============================================================================
# Passos Incrementais O(1) por Vizinho (modificam `s` in-place na 1ª melhoria)
# ==============================================================================


def _passo_swap_inc(
    s: List[int],
    d: List[List[float]],
    avaliador: AvaliadorCusto | None = None,
) -> Tuple[bool, float]:
    """
    Entradas:
    * s: Solução inicial
    * d: Matriz de custos
    Saida:
    * (houve_melhoria, custo)

    """
    m = len(s)
    #  loop aninhado para cada troca
    #  v -> primeiro vertice, u -> segundo vertice
    for i in range(1, m - 2):
        # a -> v anterior, x -> v, b -> v seguinte
        prev_v, v, pos_v = s[i - 1] - 1, s[i] - 1, s[i + 1] - 1
        custo_x = d[prev_v][v] + d[v][pos_v]  # Custo total do v
        for j in range(i + 1, m - 1):
            if avaliador is not None:
                avaliador.registrar_avaliacao()
            # y -> j
            u, pos_u = s[j] - 1, s[j + 1] - 1
            # se sao adjacentes
            if j == i + 1:
                delta = (d[prev_v][u] + d[u][v] + d[v][pos_u]) - (
                    d[prev_v][v] + d[v][u] + d[u][pos_u]
                )
            else:
                c = s[j - 1] - 1
                delta = (d[prev_v][u] + d[u][pos_v] + d[c][v] + d[v][pos_u]) - (
                    custo_x + d[c][u] + d[u][pos_u]
                )
            if delta < -_EPS:
                s[i], s[j] = s[j], s[i]
                return True, delta
    return False, 0.0


def _passo_shift_inc(
    s: List[int],
    d: List[List[float]],
    avaliador: AvaliadorCusto | None = None,
) -> Tuple[bool, float]:
    """ """
    m = len(s)

    for i in range(1, m - 1):
        prev_u, u, pos_u = s[i - 1] - 1, s[i] - 1, s[i + 1] - 1
        custo_u = d[prev_u][u] + d[u][pos_u]
        add_adj_u = d[prev_u][pos_u]
        for j in range(1, m - 1):
            if j == i or j == i - 1:
                continue
            if avaliador is not None:
                avaliador.registrar_avaliacao()
            if i < j:
                v, pos_v = s[j] - 1, s[j + 1] - 1
                # custo da ligacao direta sem u +
                delta = (add_adj_u + d[v][u] + d[u][pos_v]) - (custo_u + d[v][pos_v])
            else:
                prev_v, v = s[j - 1] - 1, s[j] - 1
                delta = (d[prev_v][u] + d[u][v] + add_adj_u) - (d[prev_v][v] + custo_u)
            if delta < -_EPS:
                vert = s.pop(i)
                s.insert(j, vert)
                return True, delta
    return False, 0.0


# TODO :Renomear para 2-opt
def _passo_inversao_inc(
    s: List[int],
    d: List[List[float]],
    avaliador: AvaliadorCusto | None = None,
) -> Tuple[bool, float]:
    """2-opt incremental. Custo O(n^2)"""
    m = len(s)
    for l in range(1, m - 2):
        a, b = s[l - 1] - 1, s[l] - 1
        rem_ab = d[a][b]
        for r in range(l + 1, m - 1):
            if avaliador is not None:
                avaliador.registrar_avaliacao()
            c, e = s[r] - 1, s[r + 1] - 1
            delta = (d[a][c] + d[b][e]) - (rem_ab + d[c][e])
            if delta < -_EPS:
                s[l : r + 1] = reversed(s[l : r + 1])
                return True, delta
    return False, 0.0


# TODO : Gambiarra satanica pra n ter que mudar as assinaturas. Tirar depois
_PASSOS_INCREMENTAIS: Dict[
    str,
    Callable[[List[int], List[List[float]], AvaliadorCusto | None], Tuple[bool, float]],
] = {
    "swap": _passo_swap_inc,
    "shift": _passo_shift_inc,
    "inversao": _passo_inversao_inc,
}


# ==============================================================================
# Estratégias de Busca Local
# ==============================================================================


def busca_local_primeira_melhoria(
    solucao: List[int],
    custo_original: float,
    heuristica: Callable[[List[int]], Generator[List[int], None, None]],
    grafo_np: MatrizCusto,
    avaliador: AvaliadorCusto | None = None,
) -> Tuple[List[int], float]:
    """
    Executa busca local usando a estratégia de primeira melhoria (First Improvement).
    Usa avaliação incrementalpara swap, shift e inversao (assumindo matriz
    simétrica em inversao); faz fallback para avaliação completa em heurísticas customizadas.
    """
    d = avaliador.d if avaliador is not None else preparar_matriz_custo(grafo_np)
    passo_inc = _PASSOS_INCREMENTAIS.get(getattr(heuristica, "__name__", ""))

    if passo_inc is not None:
        solucao_atual = list(solucao)
        custo_atual = float(custo_original)
        try:
            while True:
                melhorou, delta = passo_inc(solucao_atual, d, avaliador)
                if not melhorou:
                    break
                custo_atual += delta
        except LimiteAvaliacoesExcedido:
            pass
        if avaliador is not None:
            return solucao_atual, avaliador.calcular_custo(solucao_atual, contar=False)
        return solucao_atual, calcular_custo(solucao_atual, d)

    custo_atual = float(custo_original)
    solucao_atual = solucao
    melhoria = True

    # Fallback para o calcular custo normal
        while melhoria:
            melhoria = False
            for nova_solucao in heuristica(solucao_atual):
                novo_custo = (
                    avaliador.calcular_custo(nova_solucao)
                    if avaliador is not None
                    else calcular_custo(nova_solucao, d)
                )
                if novo_custo < custo_atual - _EPS:
                    solucao_atual = nova_solucao
                    custo_atual = novo_custo
                    melhoria = True
                    break
    except LimiteAvaliacoesExcedido:
        pass

    return solucao_atual, custo_atual


def busca_local_basic_vnd(
    solucao_inicial: List[int],
    custo_inicial: float,
    heuristicas_busca_local: List[Callable],
    grafo_np: MatrizCusto,
    avaliador: AvaliadorCusto | None = None,
) -> Tuple[List[int], float, Dict[str, int], int]:
    """
    Basic Variable Neighborhood Descent (Basic-VND).
    Explora sequencialmente uma lista de vizinhanças. Sempre que uma melhoria
    é encontrada, reinicia na primeira vizinhança (k = 0).
    """
    d = avaliador.d if avaliador is not None else preparar_matriz_custo(grafo_np)
    melhor_caminho = list(solucao_inicial)
    melhor_custo = float(custo_inicial)

    execucoes_por_heuristica = {h.__name__: 0 for h in heuristicas_busca_local}
    num_reinicios_vnd = -1

    k = 0
    while k < len(heuristicas_busca_local):
        if k == 0:
            num_reinicios_vnd += 1

        heuristica = heuristicas_busca_local[k]
        execucoes_por_heuristica[heuristica.__name__] += 1

        solucao, custo_local = busca_local_primeira_melhoria(
            melhor_caminho, melhor_custo, heuristica, d, avaliador=avaliador
        )

        if custo_local < melhor_custo - _EPS:
            melhor_caminho = solucao
            melhor_custo = custo_local
            k = 0  # reinicia o VND
        else:
            k += 1

        if avaliador is not None and avaliador.esgotado:
            break

    return melhor_caminho, melhor_custo, execucoes_por_heuristica, num_reinicios_vnd


def busca_local_pipe_vnd(
    solucao_inicial: List[int],
    custo_inicial: float,
    heuristicas_busca_local: List[Callable],
    grafo_np: MatrizCusto,
    avaliador: AvaliadorCusto | None = None,
    vnd = busca_local_primeira_melhoria
) -> Tuple[List[int], float, Dict[str, int], int]:
    """
    Pipe Variable Neighborhood Descent (Pipe-VND).
    Explora sequencialmente uma lista de vizinhanças: permanece na vizinhança
    atual enquanto houver melhoria e, ao atingir ótimo local nela, avança para
    a próxima vizinhança (k + 1) sem reiniciar em k = 0.
    """
    d = avaliador.d if avaliador is not None else preparar_matriz_custo(grafo_np)
    caminho_atual = list(solucao_inicial)
    custo_atual = float(custo_inicial)
    execucoes_por_heuristica = {h.__name__: 0 for h in heuristicas_busca_local}

    try:
        for heuristica in heuristicas_busca_local:
            nome = heuristica.__name__
            passo_inc = _PASSOS_INCREMENTAIS.get(nome)
            melhoria = True

            if passo_inc is not None:
                while melhoria:
                    execucoes_por_heuristica[nome] += 1
                    melhoria, delta = passo_inc(caminho_atual, d, avaliador)
                    if melhoria:
                        custo_atual += delta
            else:
                while melhoria:
                    melhoria = False
                    execucoes_por_heuristica[nome] += 1
                    for nova_solucao in heuristica(caminho_atual):
                        novo_custo = (
                            avaliador.calcular_custo(nova_solucao)
                            if avaliador is not None
                            else calcular_custo(nova_solucao, d)
                        )
                        if novo_custo < custo_atual - _EPS:
                            caminho_atual = nova_solucao
                            custo_atual = novo_custo
                            melhoria = True
                            break
    except LimiteAvaliacoesExcedido:
        pass

    custo_final = (
        avaliador.calcular_custo(caminho_atual, contar=False)
        if avaliador is not None
        else calcular_custo(caminho_atual, d)
    )
    return caminho_atual, custo_final, execucoes_por_heuristica, 0


# ==============================================================================
# Aplicação de Pipelines
# ==============================================================================

# TODO : Mover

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
