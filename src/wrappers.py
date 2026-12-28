"""
High-level method wrappers for simple method invocations as in notebook Cell 79.
"""

import pandas as pd

from src.constructive import insercao_mais_barata, vizinho_mais_proximo
from src.local_search import (
    busca_local_primeira_melhoria,
    inversao,
    shift,
    swap,
)
from src.metaheuristics.genetic import (
    algoritmo_genetico,
    cruzamento,
    elitismo,
    mutacao_inversao,
    renovacao_elitismo,
    renovacao_elitismo_parcial,
)
from src.metaheuristics.memetic import algoritmo_memetico


def m_vmp(grafo: pd.DataFrame) -> tuple[list[int], float]:
    """Executa Vizinho Mais Próximo iniciando na cidade 1."""
    return vizinho_mais_proximo(grafo, 1)


def m_imb(grafo: pd.DataFrame) -> tuple[list[int], float]:
    """Executa Inserção Mais Barata iniciando na cidade 1."""
    return insercao_mais_barata(grafo, 1)


def m_vmp_bl(grafo: pd.DataFrame) -> tuple[list[int], float]:
    """Executa VMP seguido do pipeline sequencial de buscas locais (swap, shift, inversao)."""
    rota, custo = vizinho_mais_proximo(grafo, 1)
    grafo_np = grafo.to_numpy()
    for h in [swap, shift, inversao]:
        rota, custo = busca_local_primeira_melhoria(rota, custo, h, grafo_np)
    return rota, custo


def m_imb_bl(grafo: pd.DataFrame) -> tuple[list[int], float]:
    """Executa IMB seguido do pipeline sequencial de buscas locais (swap, shift, inversao)."""
    rota, custo = insercao_mais_barata(grafo, 1)
    grafo_np = grafo.to_numpy()
    for h in [swap, shift, inversao]:
        rota, custo = busca_local_primeira_melhoria(rota, custo, h, grafo_np)
    return rota, custo


def m_ga(
    grafo: pd.DataFrame,
    populacao: list[tuple[list[int], float]] | None = None,
    numero_geracoes: int | None = None,
    n_avaliacoes: int | None = None,
) -> tuple[list[int], float]:
    """Executa Algoritmo Genético usando os parâmetros padrão definidos na metaheurística."""
    kwargs = {"n_avaliacoes": n_avaliacoes} if n_avaliacoes is not None else {}
    resultado = algoritmo_genetico(
        grafo,
        populacao,
        numero_geracoes=numero_geracoes,
        mutacao=mutacao_inversao,
        selecao=elitismo,
        cruzamento_fn=cruzamento,
        renovacao=renovacao_elitismo_parcial,
        **kwargs,
    )
    return min(resultado, key=lambda x: x[1])


def m_memetico(
    grafo: pd.DataFrame,
    populacao: list[tuple[list[int], float]] | None = None,
    verbose: bool = False,
    numero_geracoes: int | None = None,
    n_avaliacoes: int | None = None,
) -> tuple[list[int], float]:
    """Executa Algoritmo Memético usando os parâmetros padrão definidos na metaheurística."""
    kwargs = {"n_avaliacoes": n_avaliacoes} if n_avaliacoes is not None else {}
    pop_final, _, _ = algoritmo_memetico(
        grafo,
        populacao,
        numero_geracoes=numero_geracoes,
        mutacao=mutacao_inversao,
        selecao=elitismo,
        cruzamento_fn=cruzamento,
        renovacao=renovacao_elitismo,
        heuristicas_busca_local=[swap, shift, inversao],
        verbose=verbose,
        **kwargs,
    )
    return min(pop_final, key=lambda x: x[1])
