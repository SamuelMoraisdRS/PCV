"""
High-level method wrappers for simple method invocations as in notebook Cell 79.
"""

from typing import List, Tuple
import pandas as pd

from src.constructive import vizinho_mais_proximo, insercao_mais_barata
from src.local_search import (
    busca_local_primeira_melhoria,
    swap,
    shift,
    inversao,
)
from src.metaheuristics.genetic import (
    algoritmo_genetico,
    cruzamento,
    elitismo,
    mutacao_inversao,
    renovacao_elitismo,
)
from src.metaheuristics.memetic import algoritmo_memetico


def m_vmp(grafo: pd.DataFrame) -> Tuple[List[int], float]:
    """Executa Vizinho Mais Próximo iniciando na cidade 1."""
    return vizinho_mais_proximo(grafo, 1)


def m_imb(grafo: pd.DataFrame) -> Tuple[List[int], float]:
    """Executa Inserção Mais Barata iniciando na cidade 1."""
    return insercao_mais_barata(grafo, 1)


def m_vmp_bl(grafo: pd.DataFrame) -> Tuple[List[int], float]:
    """Executa VMP seguido do pipeline sequencial de buscas locais (swap, shift, inversao)."""
    rota, custo = vizinho_mais_proximo(grafo, 1)
    grafo_np = grafo.to_numpy()
    for h in [swap, shift, inversao]:
        rota, custo = busca_local_primeira_melhoria(rota, custo, h, grafo_np)
    return rota, custo


def m_imb_bl(grafo: pd.DataFrame) -> Tuple[List[int], float]:
    """Executa IMB seguido do pipeline sequencial de buscas locais (swap, shift, inversao)."""
    rota, custo = insercao_mais_barata(grafo, 1)
    grafo_np = grafo.to_numpy()
    for h in [swap, shift, inversao]:
        rota, custo = busca_local_primeira_melhoria(rota, custo, h, grafo_np)
    return rota, custo


def m_ga(grafo: pd.DataFrame, populacao: List[Tuple[List[int], float]]) -> Tuple[List[int], float]:
    """Executa Algoritmo Genético com configuração padrão do artigo (100 gerações, mutação 0.4)."""
    resultado = algoritmo_genetico(
        grafo,
        populacao,
        numero_iteracoes=100,
        taxa_mutacao=0.4,
        mutacao=mutacao_inversao,
        selecao=elitismo,
        cruzamento_fn=cruzamento,
        renovacao=renovacao_elitismo,
    )
    return min(resultado, key=lambda x: x[1])


def m_memetico(
    grafo: pd.DataFrame,
    populacao: List[Tuple[List[int], float]],
    verbose: bool = False
) -> Tuple[List[int], float]:
    """Executa Algoritmo Memético com configuração padrão (20 gerações, mutação 0.3, BL 0.2)."""
    pop_final, _, _ = algoritmo_memetico(
        grafo,
        populacao,
        numero_iteracoes=20,
        taxa_mutacao=0.3,
        mutacao=mutacao_inversao,
        selecao=elitismo,
        cruzamento_fn=cruzamento,
        renovacao=renovacao_elitismo,
        heuristicas_busca_local=[swap, shift, inversao],
        probabilidade_busca_local=0.2,
        verbose=verbose
    )
    return min(pop_final, key=lambda x: x[1])
