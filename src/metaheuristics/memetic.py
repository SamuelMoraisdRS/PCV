"""
Memetic Algorithm (AM / Algoritmo Memético) for PCV.
Combines a genetic algorithm loop with local search improvement on offspring.
"""

import random
import time
from collections.abc import Callable

import pandas as pd

from src.config import (
    MAX_AVALIACOES,
    MEMETIC_POP_SIZE,
    MEMETIC_PROB_BUSCA_LOCAL,
    MEMETIC_PROP_GREEDY,
    MEMETIC_TAXA_MUTACAO,
)
from src.cost import AvaliadorCusto, LimiteAvaliacoesExcedido
from src.local_search import busca_local_pipe_vnd
from src.metaheuristics.genetic import (
    criar_populacao,
    crossover_ox,
    cruzamento,
    elitismo,
    mutacao_inversao,
    mutacao_swap,
    renovacao_elitismo,
)


def algoritmo_memetico(
    grafo: pd.DataFrame,
    populacao_inicial: list[tuple[list[int], float]] | None = None,
    numero_geracoes: int | None = None,
    taxa_mutacao: float = MEMETIC_TAXA_MUTACAO,
    mutacao: Callable = mutacao_inversao,
    selecao: Callable = elitismo,
    cruzamento_fn: Callable = cruzamento,
    renovacao: Callable = renovacao_elitismo,
    heuristicas_busca_local: list[Callable] | None = None,
    probabilidade_busca_local: float = MEMETIC_PROB_BUSCA_LOCAL,
    crossover_operator: Callable = crossover_ox,
    n_avaliacoes: int = MAX_AVALIACOES,
    tamanho_populacao: int = MEMETIC_POP_SIZE,
    vertice_inicial: int = 1,
    proporcao_gulosas: float = MEMETIC_PROP_GREEDY,
    verbose: bool = True,
) -> tuple[list[tuple[list[int], float]], list[tuple[list[int], float]], list[float]]:
    """
    Algoritmo Memético+VND:
    Se `populacao_inicial` for None, gera a população inicial dentro do
    orçamento de `n_avaliacoes` e do tempo de execução do algoritmo.
    A cada geração, aplica seleção, crossover, mutação e, com probabilidade
    probabilidade_busca_local, aplica busca local Pipe-VND aos descendentes.
    Para ao atingir n_avaliacoes ou numero_geracoes (quando especificado).
    """
    if heuristicas_busca_local is None:
        from src.local_search import inversao, shift, swap

        heuristicas_busca_local = [swap, shift, inversao]

    grafo_np = grafo.to_numpy()
    avaliador = AvaliadorCusto(grafo_np, max_avaliacoes=n_avaliacoes)
    if populacao_inicial is None:
        populacao_atual = criar_populacao(
            grafo,
            tamanho=tamanho_populacao,
            vertice_inicial=vertice_inicial,
            proporcao_gulosas=proporcao_gulosas,
            avaliador=avaliador,
            verbose=verbose,
        )
    else:
        populacao_atual = list(populacao_inicial)

    melhores = []
    tempos = []

    n_genitores = len(populacao_atual) // 2
    # if verbose:
    #    print(f"Numero de genitores: {n_genitores}")

    arg_cruz = avaliador.d if cruzamento_fn is cruzamento else grafo_np
    arg_mut = avaliador.d if mutacao in (mutacao_inversao, mutacao_swap) else grafo_np

    # print(f"Tamanho populacao {len(populacao_atual)}")
    # print(f"Taxa mutacao {taxa_mutacao}")
    # print(f"Prob bl {probabilidade_busca_local}")
    geracao = 0
    while not avaliador.esgotado:
        if numero_geracoes is not None and geracao >= numero_geracoes:
            break
        tempo_comeco = time.perf_counter()

        genitores = selecao(populacao_atual, n_genitores)
        offsprings = (
            cruzamento_fn(crossover_operator, genitores, arg_cruz, avaliador=avaliador)
            if cruzamento_fn is cruzamento
            else cruzamento_fn(crossover_operator, genitores, arg_cruz)
        )
        if not avaliador.esgotado:
            offsprings = (
                mutacao(offsprings, taxa_mutacao, arg_mut, avaliador=avaliador)
                if mutacao in (mutacao_inversao, mutacao_swap)
                else mutacao(offsprings, taxa_mutacao, arg_mut)
            )

        novos_offsprings = []
        for idx, item in enumerate(offsprings):
            if isinstance(item, tuple):
                individuo, custo_individuo = item
            else:
                if avaliador.esgotado:
                    break
                individuo = item
                try:
                    custo_individuo = avaliador.calcular_custo(individuo)
                except LimiteAvaliacoesExcedido:
                    break

            # Aplicação probabilística de busca local no indivíduo
            if not avaliador.esgotado and random.random() < probabilidade_busca_local:
                nova_rota, novo_custo, _, _ = busca_local_pipe_vnd(
                    individuo,
                    custo_individuo,
                    heuristicas_busca_local,
                    avaliador.d,
                    avaliador=avaliador,
                )
                if novo_custo < custo_individuo:
                    individuo = nova_rota
                    custo_individuo = novo_custo

            novos_offsprings.append((individuo, custo_individuo))
            if avaliador.esgotado:
                for restante in offsprings[idx + 1 :]:
                    if isinstance(restante, tuple):
                        novos_offsprings.append(restante)
                break

        tempo_fim = time.perf_counter()
        tempos.append(tempo_fim - tempo_comeco)

        if novos_offsprings:
            populacao_atual = renovacao(
                populacao_atual, novos_offsprings, len(populacao_atual)
            )
        melhor_ind = min(populacao_atual, key=lambda x: x[1])
        melhor_custo_geracao = melhor_ind[1]
        melhores.append(melhor_ind)
        geracao += 1

        if verbose:
            total_str = str(numero_geracoes) if numero_geracoes is not None else "∞"
            print(
                f"Geração {geracao}/{total_str} | "
                f"Melhor Custo: {melhor_custo_geracao:.2f} | "
                f"Avaliações: {avaliador.avaliacoes}/{n_avaliacoes} | "
                f"Pop: {len(populacao_atual)}"
            )

    print(f"Geracoes(memetico): {geracao}")
    return populacao_atual, melhores, tempos
