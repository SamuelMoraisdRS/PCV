"""
GRASP (Greedy Randomized Adaptive Search Procedure) para o PCV.

Implementa a fase construtiva clássica do GRASP com LRC gulosa
controlada pelo parâmetro alpha, conforme Feo & Resende (1995).
"""

import math
import random
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import GRASP_ALPHA_CLASSIC, GRASP_ALPHA_MEAN, MAX_AVALIACOES
from src.cost import AvaliadorCusto, LimiteAvaliacoesExcedido
from src.local_search import busca_local_pipe_vnd


class LRC(ABC):
    """
    Lista Restrita de Candidatos — base para todas as variantes.

    `reconstruir` é o método template: calcula custos e estatísticas
    em uma única passada O(n), e delega a seleção para `_filtrar`.
    """

    def __init__(self) -> None:
        self.custos: Dict[int, float] = {}
        self.candidatos: set = set()

    def reconstruir(
        self,
        atual: int,
        cidades_disponiveis: set,
        grafo_np: np.ndarray,
    ) -> None:
        """Reconstrói a LRC para o vértice atual. Complexidade O(n)."""
        self.custos.clear()
        self.candidatos.clear()

        if not cidades_disponiveis:
            return

        c_min = math.inf
        c_max = -math.inf
        soma = 0.0

        # Passada única: custos + min/max/média (O(n))
        for c in cidades_disponiveis:
            custo = grafo_np[atual - 1][c - 1]
            self.custos[c] = custo
            c_min = min(c_min, custo)
            c_max = max(c_max, custo)
            soma += custo

        media = soma / len(cidades_disponiveis)
        self._filtrar(c_min, c_max, media)

    @abstractmethod
    def _filtrar(self, c_min: float, c_max: float, media: float) -> None:
        """Preenche `self.candidatos` conforme a regra da variante"""
        ...

    def sortear(self) -> int:
        return random.choice(tuple(self.candidatos))

    def remover(self, cidade: int) -> None:
        self.candidatos.discard(cidade)
        self.custos.pop(cidade, None)

    def __len__(self) -> int:
        return len(self.candidatos)

    def __contains__(self, cidade: int) -> bool:
        return cidade in self.candidatos


class LRCAlpha(LRC):
    """
    LRC clássica (Feo & Resende, 1995).
    threshold = c_min + alpha * (c_max - c_min).
    alpha=0 -> escolha gulosa (só o melhor); alpha=1 → todos os candidatos (aleatprio).
    """

    def __init__(self, alpha: float) -> None:
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha deve estar em [0, 1]; recebido {alpha}")
        self.alpha = alpha

    def _filtrar(self, c_min: float, c_max: float, media: float) -> None:
        threshold = c_min + self.alpha * (c_max - c_min)
        for c, custo in self.custos.items():
            if custo <= threshold:
                self.candidatos.add(c)


class LRCMean(LRC):
    """
    Threshold pela média (fixo).
    Candidatos com custo <= média entram na LRC
    """

    def _filtrar(self, c_min: float, c_max: float, media: float) -> None:
        for c, custo in self.custos.items():
            if custo <= media:
                self.candidatos.add(c)


class LRCMeanAlpha(LRC):
    """
    Média como threshold + alpha como fração dos melhores abaixo da média.

    - Filtra candidatos com custo <= média.
    - Ordena esses candidatos por custo (asc).
    - Mantém apenas ceil(alpha * |abaixo_da_média|) melhores (mín. 1).

    alpha próximo de 0 → LRC muito restrita (só os melhores abaixo da média).
    alpha = 1.0      → LRC igual a LRCMean (todos abaixo da média).
    """

    def __init__(self, alpha: float) -> None:
        super().__init__()
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"alpha deve estar em (0, 1]; recebido {alpha}")
        self.alpha = alpha

    def _filtrar(self, c_min: float, c_max: float, media: float) -> None:
        abaixo = [(c, custo) for c, custo in self.custos.items() if custo <= media]
        if not abaixo:
            return

        abaixo.sort(key=lambda x: x[1])  # O(k log k), k ≤ n
        k = max(1, math.ceil(self.alpha * len(abaixo)))
        for c, _ in abaixo[:k]:
            self.candidatos.add(c)


# ==============================================================================
# Fábrica
# ==============================================================================


# NOTE: Ver se precisa
def criar_lrc(tipo: str, alpha: float | None = None) -> LRC:
    """
    Factory para a LRC.
    """
    if tipo == "alpha":
        if alpha is None:
            raise ValueError("tipo='alpha' requer alpha")
        return LRCAlpha(alpha)
    if tipo == "mean":
        return LRCMean()
    if tipo == "mean_alpha":
        if alpha is None:
            raise ValueError("tipo='mean_alpha' requer alpha")
        return LRCMeanAlpha(alpha)
    raise ValueError(f"Tipo de LRC desconhecido: {tipo!r}")


def _grasp_loop(
    grafo_np: np.ndarray,
    lrc: LRC,
    vertice_inicial: int,
    heuristicas_busca_local: List[Callable] | None,
    max_iter_sem_melhoria: int | None = None,
    n_avaliacoes: int = MAX_AVALIACOES,
) -> Tuple[List[int], float]:
    """
    Loop multi-start do GRASP: constrói, refina (opcional), guarda a melhor.
    Para ao atingir n_avaliacoes ou max_iter_sem_melhoria (quando especificado).

    Reutiliza o mesmo objeto `lrc` entre iterações (evita re-alocações).
    """
    melhor_solucao: List[int] | None = None
    melhor_custo = math.inf
    avaliador = AvaliadorCusto(grafo_np, max_avaliacoes=n_avaliacoes)
    iter_sem_melhoria = 0
    while not avaliador.esgotado:
        if (
            max_iter_sem_melhoria is not None
            and iter_sem_melhoria >= max_iter_sem_melhoria
        ):
            break

        try:
            avaliador.registrar_avaliacao()
        except LimiteAvaliacoesExcedido:
            break

        solucao, custo = _construir_solucao_grasp(grafo_np, lrc, vertice_inicial)

        if heuristicas_busca_local is not None and not avaliador.esgotado:
            solucao, custo, _, _ = busca_local_pipe_vnd(
                solucao,
                custo,
                heuristicas_busca_local,
                avaliador.d,
                avaliador=avaliador,
            )

        if custo < melhor_custo - 1e-9:
            melhor_solucao = solucao
            melhor_custo = custo
            iter_sem_melhoria = 0
        else:
            iter_sem_melhoria += 1

    return melhor_solucao, melhor_custo


def _construir_solucao_grasp(
    grafo_np: np.ndarray,
    lrc: LRC,
    vertice_inicial: int = 1,
) -> tuple[list[int], float]:
    """Constrói uma solução via GRASP (LRC já configurada). O(n²) por construção."""
    n = grafo_np.shape[0]
    solucao = [vertice_inicial]
    disponiveis = set(range(1, n + 1))
    disponiveis.discard(vertice_inicial)
    atual = vertice_inicial
    custo = 0.0

    while len(disponiveis):
        lrc.reconstruir(atual, disponiveis, grafo_np)
        # print(f"Atual: {atual}")
        # print(f"Disponíveis: {disponiveis}")
        proxima = lrc.sortear()
        custo += float(grafo_np[atual - 1, proxima - 1])
        solucao.append(proxima)
        disponiveis.discard(proxima)
        atual = proxima

    custo += float(grafo_np[atual - 1, vertice_inicial - 1])
    solucao.append(vertice_inicial)
    return solucao, custo


# Variante 1 — GRASP basico com LRCAlpha (Feo & Resende, 1995)
def grasp_alpha(
    grafo: pd.DataFrame,
    alpha: float = GRASP_ALPHA_CLASSIC,
    max_iter_sem_melhoria: int | None = None,
    vertice_inicial: int = 1,
    heuristicas_busca_local: List[Callable] | None = None,
    n_avaliacoes: int = MAX_AVALIACOES,
) -> Tuple[List[int], float]:
    """
    GRASP clássico com Lista Restrita de Candidatos baseada em intervalo.

    A LRC inclui candidatos com custo ≤ c_min + alpha · (c_max − c_min).

    Parâmetros
    ----------
    grafo : pd.DataFrame
        Matriz de custos (n × n).
    alpha : float em [0, 1]
        Parâmetro guloso do GRASP clássico.
          alpha = 0 → só o melhor candidato (puro guloso)
          alpha = 1 → todos os candidatos (puro aleatório)
    max_iter_sem_melhoria : int | None
        Número máximo de iterações consecutivas sem melhoria (None = sem limite).
    vertice_inicial : int
        Cidade de partida (default 1 = Angicos).
    heuristicas_busca_local : List[Callable] | None
        Se fornecido, aplica busca local (Pipe-VND) a cada solução construída.
        Se None, comportamento é GRASP construtivo puro.
    n_avaliacoes : int
        Orçamento máximo de avaliações da função objetivo.

    Retorna
    -------
    (List[int], float)
        Melhor solução encontrada e seu custo.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha deve estar em [0, 1]; recebido {alpha}")

    grafo_np = grafo.to_numpy()
    lrc = LRCAlpha(alpha=alpha)

    return _grasp_loop(
        grafo_np,
        lrc,
        vertice_inicial,
        heuristicas_busca_local,
        max_iter_sem_melhoria=max_iter_sem_melhoria,
        n_avaliacoes=n_avaliacoes,
    )


# Variante 2 — GRASP com LRCMean (limite fixo na média)
def grasp_mean(
    grafo: pd.DataFrame,
    max_iter_sem_melhoria: int | None = None,
    vertice_inicial: int = 1,
    heuristicas_busca_local: List[Callable] | None = None,
    n_avaliacoes: int = MAX_AVALIACOES,
) -> Tuple[List[int], float]:
    """
    GRASP com Lista Restrita de Candidatos baseada na média dos custos.

    A LRC inclui todos os candidatos com custo ≤ média dos custos disponíveis.
    Não possui parâmetro alpha: a restrição é determinada pela distribuição
    dos custos no vértice atual.

    Parâmetros
    ----------
    grafo : pd.DataFrame
        Matriz de custos (n × n).
    max_iter_sem_melhoria : int | None
        Número máximo de iterações consecutivas sem melhoria (None = sem limite).
    vertice_inicial : int
        Cidade de partida (default 1).
    heuristicas_busca_local : List[Callable] | None
        Se fornecido, aplica busca local (Pipe-VND) a cada solução.
    n_avaliacoes : int
        Orçamento máximo de avaliações da função objetivo.

    Retorna
    -------
    (List[int], float)
        Melhor solução encontrada e seu custo.
    """
    grafo_np = grafo.to_numpy()
    lrc = LRCMean()

    return _grasp_loop(
        grafo_np,
        lrc,
        vertice_inicial,
        heuristicas_busca_local,
        max_iter_sem_melhoria=max_iter_sem_melhoria,
        n_avaliacoes=n_avaliacoes,
    )


# Variante 3 — GRASP com LRCMeanAlpha (média + fração dos piores)
def grasp_mean_alpha(
    grafo: pd.DataFrame,
    alpha: float = GRASP_ALPHA_MEAN,
    max_iter_sem_melhoria: int | None = None,
    vertice_inicial: int = 1,
    heuristicas_busca_local: List[Callable] | None = None,
    n_avaliacoes: int = MAX_AVALIACOES,
) -> Tuple[List[int], float]:
    """
    GRASP com LRC híbrida (média + alpha)

    A LRC é formada em dois passos:
      1. Filtra candidatos com custo ≤ média.
      2. Entre esses, mantém apenas ceil(alpha · k) melhores (menor custo),
         onde k é o número de candidatos abaixo da média (mínimo 1).

    Interpretação do parâmetro alpha (note a diferença em relação a grasp_alpha):
      alpha próximo de 0  → LRC muito restrita (só os melhores abaixo da média)
      alpha = 1.0         → LRC igual a LRCMean (todos abaixo da média)

    Parâmetros
    ----------
    grafo : pd.DataFrame
        Matriz de custos (n × n).
    alpha : float em (0, 1]
        Fração dos melhores candidatos abaixo da média.
        Diferentemente de grasp_alpha, alpha = 0 NÃO é válido (geraria LRC vazia).
    max_iter_sem_melhoria : int | None
        Número máximo de iterações consecutivas sem melhoria (None = sem limite).
    vertice_inicial : int
        Cidade de partida (default 1).
    heuristicas_busca_local : List[Callable] | None
        Se fornecido, aplica busca local (Pipe-VND) a cada solução.
    n_avaliacoes : int
        Orçamento máximo de avaliações da função objetivo.

    Retorna
    -------
    (List[int], float)
        Melhor solução encontrada e seu custo.
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha deve estar em (0, 1]; recebido {alpha}")

    grafo_np = grafo.to_numpy()
    lrc = LRCMeanAlpha(alpha=alpha)

    return _grasp_loop(
        grafo_np,
        lrc,
        vertice_inicial,
        heuristicas_busca_local,
        max_iter_sem_melhoria=max_iter_sem_melhoria,
        n_avaliacoes=n_avaliacoes,
    )
