"""
Memetic Algorithm (AM / Algoritmo Memético) for PCV.
Combines a genetic algorithm loop with local search improvement on offspring.
"""

from typing import Callable, List, Tuple
import random
import time
import pandas as pd

from src.cost import calcular_custo
from src.local_search import busca_local_primeira_melhoria
from src.metaheuristics.genetic import (
    crossover_ox,
    cruzamento,
    elitismo,
    mutacao_inversao,
    renovacao_elitismo,
)


def algoritmo_memetico(
    grafo: pd.DataFrame,
    populacao_inicial: List[Tuple[List[int], float]],
    numero_iteracoes: int = 20,
    taxa_mutacao: float = 0.3,
    mutacao: Callable = mutacao_inversao,
    selecao: Callable = elitismo,
    cruzamento_fn: Callable = cruzamento,
    renovacao: Callable = renovacao_elitismo,
    heuristicas_busca_local: List[Callable] | None = None,
    probabilidade_busca_local: float = 0.2,
    crossover_operator: Callable = crossover_ox,
    verbose: bool = True,
) -> Tuple[List[Tuple[List[int], float]], List[Tuple[List[int], float]], List[float]]:
    """
    Algoritmo Memético:
    A cada geração, aplica seleção, crossover, mutação e, com probabilidade
    probabilidade_busca_local, aplica busca local de primeira melhoria aos descendentes.
    """
    if heuristicas_busca_local is None:
        from src.local_search import swap, shift, inversao

        heuristicas_busca_local = [swap, shift, inversao]

    populacao_atual = list(populacao_inicial)
    melhores = []
    tempos = []

    n_genitores = len(populacao_atual) // 2
    if verbose:
        print(f"Numero de genitores: {n_genitores}")

    grafo_np = grafo.to_numpy()

    for iteracao in range(numero_iteracoes):
        tempo_comeco = time.perf_counter()

        genitores = selecao(populacao_atual, n_genitores)
        offsprings = cruzamento_fn(crossover_operator, genitores, grafo_np)
        offsprings = mutacao(offsprings, taxa_mutacao, grafo_np)

        novos_offsprings = []
        for item in offsprings:
            if isinstance(item, tuple):
                individuo = item[0]
            else:
                individuo = item

            custo_individuo = calcular_custo(individuo, grafo_np)

            # Aplicação probabilística de busca local no indivíduo
            if random.random() < probabilidade_busca_local:
                for heuristica in heuristicas_busca_local:
                    nova_rota, novo_custo = busca_local_primeira_melhoria(
                        individuo, custo_individuo, heuristica, grafo_np
                    )
                    if novo_custo < custo_individuo:
                        individuo = nova_rota
                        custo_individuo = novo_custo

            novos_offsprings.append((individuo, custo_individuo))

        tempo_fim = time.perf_counter()
        tempos.append(tempo_fim - tempo_comeco)

        populacao_atual = renovacao(
            populacao_atual, novos_offsprings, len(populacao_atual)
        )
        melhor_custo_geracao = populacao_atual[0][1]
        melhores.append(populacao_atual[0])

        if verbose:
            print(
                f"Geração {iteracao + 1}/{numero_iteracoes} | "
                f"Melhor Custo: {melhor_custo_geracao:.2f} | "
                f"Pop: {len(populacao_atual)}"
            )

    return populacao_atual, melhores, tempos
