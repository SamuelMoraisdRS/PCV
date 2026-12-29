"""
Evaluation and incremental cost calculation functions for TSP solutions.
"""

from collections.abc import Sequence
from typing import Union

import numpy as np

# NOTE : Usar em outros scripts
MatrizCusto = Union[np.ndarray, list[list[float]]]


def preparar_matriz_custo(grafo: MatrizCusto) -> list[list[float]]:
    """
    Transforma a matriz de distancias (Dataframe ou np.ndarray) para list[list[float]].
    Deve ser mais eficiente.
    """
    if isinstance(grafo, np.ndarray):
        if grafo.ndim == 2 and grafo.shape[1] == grafo.shape[0] + 1:
            grafo_limpo = grafo[:, 1:]
        else:
            grafo_limpo = grafo
        return grafo_limpo.tolist()
    return grafo


def calcular_custo(solucao: Sequence[int], grafo_np: MatrizCusto) -> float:
    """
    Calculo completo do custo de rota. Custo O(n). Usado apos crossover no algoritmo genetico
    """
    n_pts = len(solucao)
    if n_pts <= 1:
        return 0.0

    d = preparar_matriz_custo(grafo_np)

    custo = 0.0
    prev = solucao[0] - 1
    for prox in range(1, n_pts):
        cur = solucao[prox] - 1
        custo += d[prev][cur]
        prev = cur
    return float(custo)


# Cálculo incremental de custos

# TODO : as referencias tem subtração por 1 pela fonte de dados ser 1-based. Mudar.

# TODO : Memoizar?


def delta_swap(solucao: Sequence[int], i: int, j: int, d: list[list[float]]) -> float:
    """
    Calcula custo da solução após o swap de forma incremental. Custo O(1). faz a diferença entre a adição e remoção da aresta
    """
    if i == j:
        return 0.0
    # NOTE : Seria possível cortar pela metade as avalia
    if i > j:
        i, j = j, i

    a, x, b = solucao[i - 1] - 1, solucao[i] - 1, solucao[i + 1] - 1
    y, e = solucao[j] - 1, solucao[j + 1] - 1

    if j == i + 1:
        return (d[a][y] + d[y][x] + d[x][e]) - (d[a][x] + d[x][y] + d[y][e])

    c = solucao[j - 1] - 1
    return (d[a][y] + d[y][b] + d[c][x] + d[x][e]) - (
        d[a][x] + d[x][b] + d[c][y] + d[y][e]
    )


def delta_shift(solucao: Sequence[int], i: int, j: int, d: list[list[float]]) -> float:
    """
    Calcula custo da solução após o shift de forma incremental. Custo O(1). faz a diferença entre a adição e remoção da aresta
    """
    if i == j:
        return 0.0

    u_prev, u, u_next = solucao[i - 1] - 1, solucao[i] - 1, solucao[i + 1] - 1
    if i < j:
        v, v_next = solucao[j] - 1, solucao[j + 1] - 1
        return (d[u_prev][u_next] + d[v][u] + d[u][v_next]) - (
            d[u_prev][u] + d[u][u_next] + d[v][v_next]
        )

    v_prev, v = solucao[j - 1] - 1, solucao[j] - 1
    # print(f"v = {v}")
    return (d[v_prev][u] + d[u][v] + d[u_prev][u_next]) - (
        d[v_prev][v] + d[u_prev][u] + d[u][u_next]
    )


def delta_inversao(
    solucao: Sequence[int],
    idx_inicio: int,
    idx_fim_inclusivo: int,
    d: list[list[float]],
) -> float:
    """
    Calcula custo da solução após o a inversão (2-opt) de forma incremental. Custo O(1). faz a diferença entre a adição e remoção
    das arestas.
    """
    if idx_fim_inclusivo <= idx_inicio:
        return 0.0

    a, b = solucao[idx_inicio - 1] - 1, solucao[idx_inicio] - 1
    c, e = solucao[idx_fim_inclusivo] - 1, solucao[idx_fim_inclusivo + 1] - 1
    # Soma s novas arestas e subtrai as removidas
    return (d[a][c] + d[b][e]) - (d[a][b] + d[c][e])


class LimiteAvaliacoesExcedido(Exception):
    """Exceção lançada quando o limite máximo de avaliações da função objetivo é atingido."""


class AvaliadorCusto:
    """
    Centraliza o cálculo de custo (completo ou incremental) e contabiliza
    as avaliações da função objetivo até o limite configurado (numero global de avaliacoes da funcao objetivo).
    """

    def __init__(
        self, grafo: MatrizCusto, max_avaliacoes: int | None = 1_000_000
    ) -> None:
        self.d: list[list[float]] = preparar_matriz_custo(grafo)
        self.max_avaliacoes = max_avaliacoes
        self.avaliacoes: int = 0

    @property
    def esgotado(self) -> bool:
        """Indica se o orçamento de avaliações foi atingido."""
        return (
            self.max_avaliacoes is not None and self.avaliacoes >= self.max_avaliacoes
        )

    def registrar_avaliacao(self) -> None:
        """Incrementa o contador de avaliações ou interrompe se o limite foi atingido."""
        if self.esgotado:
            raise LimiteAvaliacoesExcedido()
        self.avaliacoes += 1

    # NOTE: Repeticao, mas não importa
    def calcular_custo(self, solucao: Sequence[int], contar: bool = True) -> float:
        """Calcula o custo completo da rota delegando para calcular_custo"""
        if contar:
            self.registrar_avaliacao()
        return calcular_custo(solucao, self.d)

    def delta_swap(
        self, solucao: Sequence[int], i: int, j: int, contar: bool = True
    ) -> float:
        """Calcula o delta incremental de swap delegando para delta_swap"""
        if contar:
            self.registrar_avaliacao()
        return delta_swap(solucao, i, j, self.d)

    def delta_shift(
        self, solucao: Sequence[int], i: int, j: int, contar: bool = True
    ) -> float:
        """Calcula o delta incremental de shift delegando para delta_shift"""
        if contar:
            self.registrar_avaliacao()
        return delta_shift(solucao, i, j, self.d)

    def delta_inversao(
        self,
        solucao: Sequence[int],
        idx_inicio: int,
        idx_fim_inclusivo: int,
        contar: bool = True,
    ) -> float:
        """Calcula o delta incremental de inversão delegando para delta_inversao"""
        if contar:
            self.registrar_avaliacao()
        return delta_inversao(solucao, idx_inicio, idx_fim_inclusivo, self.d)
