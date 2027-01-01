"""
Genetic Algorithm (GA / Algoritmo Genético) for the Traveling Salesperson Problem (PCV).
Includes population initialization, selection, crossover, mutation, and renewal operators.
"""

import math
import os
import random
import time
from typing import Callable, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    GA_NUM_EXECUCOES,
    GA_POP_SIZE,
    GA_PROP_GREEDY,
    GA_TAXA_MUTACAO,
    MAX_AVALIACOES,
)
from src.cost import (
    AvaliadorCusto,
    LimiteAvaliacoesExcedido,
    MatrizCusto,
    calcular_custo,
    delta_inversao,
    delta_swap,
    preparar_matriz_custo,
)
from src.metaheuristics.grasp import LRCAlpha, _construir_solucao_grasp


# TODO : Rever a geracao de soluções
def solucao_aleatoria(grafo: pd.DataFrame, vertice_inicial: int = 1) -> List[int]:
    """
    Gera uma rota válida aleatória iniciando e terminando em vertice_inicial.
    """
    rota = list(map(lambda i: i + 1, grafo.index))
    rota.remove(vertice_inicial)
    random.shuffle(rota)
    return [vertice_inicial] + rota + [vertice_inicial]


def criar_populacao(
    grafo: pd.DataFrame,
    tamanho: int = GA_POP_SIZE,
    vertice_inicial: int = 1,
    proporcao_gulosas: float = GA_PROP_GREEDY,
    avaliador: AvaliadorCusto | None = None,
    verbose: bool = True,
) -> List[Tuple[List[int], float]]:
    """
    Cria a população inicial sem duplicatas combinando:
    - `proporcao_gulosas`via construção gulosa aleatorizada do GRASP
    - O restante via soluções aleatórias

    Quando `avaliador` é fornecido, todas as avaliações são contabilizadas
    no orçamento de avaliações.
    """
    if not 0.0 <= proporcao_gulosas <= 1.0:
        raise ValueError(
            f"proporcao_gulosas deve estar em [0, 1]; recebido {proporcao_gulosas}"
        )

    grafo_np = grafo.to_numpy()
    n_cidades = len(grafo_np)
    max_unicas = math.factorial(max(0, n_cidades - 1)) if n_cidades <= 10 else tamanho
    tamanho_efetivo = min(tamanho, max_unicas)
    d = avaliador.d if avaliador is not None else preparar_matriz_custo(grafo_np)

    cromossomos: List[Tuple[List[int], float]] = []
    vistos: set[Tuple[int, ...]] = set()

    def _registrar(rota: List[int]) -> None:
        chave = tuple(rota)
        if chave in vistos or len(cromossomos) >= tamanho_efetivo:
            return
        custo = (
            float(avaliador.calcular_custo(rota))
            if avaliador is not None
            else float(calcular_custo(rota, d))
        )
        vistos.add(chave)
        cromossomos.append((list(rota), custo))

    try:
        # Parcela gulosa aleatorizada
        qtd_gulosas = round(proporcao_gulosas * tamanho_efetivo)
        # NOTE : Há chances de repetição na geração das soluções gulosas, então fazemos :
        tentativas = 0
        max_tentativas = max(200, qtd_gulosas * 20)
        while len(cromossomos) < qtd_gulosas and tentativas < max_tentativas:
            if avaliador is not None and avaliador.esgotado:
                break
            progresso = tentativas / max_tentativas
            # NOTE : lower bound em 0.1 porque sempre precisa ser aleatorizado

            # HACK : Aritmética no upper bound é jeito de tentar aumentar a
            # aleatoriedade se houver repetição nas tentativas. O valor aumenta com `progresso`,
            # e é limitado por 1. Quanto mais tentativas gerarem clones, mais upper bound sobe.
            # Chega em 1 para as instâncias 11 e 12.
            alpha = random.uniform(0.1, min(1.0, 0.4 + 0.6 * progresso))
            print(f"alpha usado para gerar a população: {alpha}")
            print(f"número de tentativas: {tentativas}")
            print(f"Upper bound: {0.4 + 0.6 * progresso}")
            rota_grasp, _ = _construir_solucao_grasp(
                grafo_np, LRCAlpha(alpha), vertice_inicial=vertice_inicial
            )
            tentativas += 1
            _registrar(rota_grasp)

        while len(cromossomos) < tamanho_efetivo:
            if avaliador is not None and avaliador.esgotado:
                break
            _registrar(solucao_aleatoria(grafo, vertice_inicial))
    except LimiteAvaliacoesExcedido:
        pass

    populacao_ordenada = sorted(cromossomos, key=lambda x: x[1])

    if verbose and populacao_ordenada:
        print(
            f"População criada. "
            f"Tamanho final (sem duplicatas): {len(populacao_ordenada)} | "
            f"Melhor custo: {populacao_ordenada[0][1]:.2f}"
        )

    return populacao_ordenada


# ==============================================================================
# Operadores de Seleção
# ==============================================================================


def elitismo(populacao: List[Tuple[List[int], float]], num_pares: int) -> List[Tuple]:
    """
    Seleção por Elitismo: emparelha cada um dos melhores indivíduos com outro
    selecionado aleatoriamente da elite para equilibrar pressão e diversidade.
    """
    populacao_ordenada = sorted(populacao, key=lambda x: x[1])
    genitores = []

    for i in range(0, num_pares):
        segundo_genitor = random.choice(range(0, num_pares))
        if segundo_genitor == i:
            opcoes = [j for j in range(num_pares) if j != i]
            if opcoes:
                segundo_genitor = random.choice(opcoes)
        genitores.append((populacao_ordenada[i], populacao_ordenada[segundo_genitor]))
    return genitores


def torneio(
    populacao: List[Tuple[List[int], float]], num_pares: int, tamanho_torneio: int = 3
) -> List[Tuple]:
    """
    Seleção por Torneio: seleciona competidores aleatórios e escolhe o de menor custo.
    """
    genitores = []
    for _ in range(num_pares):
        competidores_1 = random.sample(populacao, k=tamanho_torneio)
        pai1 = min(competidores_1, key=lambda x: x[1])
        competidores_2 = random.sample(populacao, k=tamanho_torneio)
        pai2 = min(competidores_2, key=lambda x: x[1])
        genitores.append((pai1, pai2))
    return genitores


# ==============================================================================
# Operadores de Crossover
# ==============================================================================


def crossover_ox(
    genitor_1: List[int], genitor_2: List[int]
) -> Tuple[List[int], List[int]]:
    """
    Order Crossover (OX): preserva a ordem relativa e garante permutação válida.
    """
    ponto = random.choice(range(1, len(genitor_1) - 1))

    offspring_1, offspring_2 = genitor_1[:ponto], genitor_2[:ponto]
    vertices_incluidos1, vertices_incluidos2 = set(offspring_1), set(offspring_2)

    for i in genitor_2:
        if i not in vertices_incluidos1:
            offspring_1.append(i)
            vertices_incluidos1.add(i)
    offspring_1.append(genitor_1[0])

    for i in genitor_1:
        if i not in vertices_incluidos2:
            offspring_2.append(i)
            vertices_incluidos2.add(i)
    offspring_2.append(genitor_2[0])

    return offspring_1, offspring_2


def crossover_1_ponto(
    cromossomo_1: List[int], cromossomo_2: List[int]
) -> Tuple[List[int], List[int]]:
    """
    Crossover de 1 Ponto com reparação para o PCV.
    """
    n = len(cromossomo_1)
    mid = n // 2
    offspring_1 = cromossomo_1[0:mid] + cromossomo_2[mid:n]
    offspring_2 = cromossomo_2[0:mid] + cromossomo_1[mid:n]
    offsprings = [offspring_1, offspring_2]

    vertices = set(range(2, n))
    for i, offspring in enumerate(offsprings):
        vertices_no_offspring = set(offspring)
        if 1 in vertices_no_offspring:
            vertices_no_offspring.remove(1)
        if len(vertices_no_offspring) < n - 1:
            novo_offspring = offspring[0:mid]
            controle = set(offspring[1:mid])
            for v in offspring[mid:]:
                if v in controle:
                    novo_v = vertices_no_offspring.pop() if vertices_no_offspring else v
                else:
                    novo_v = v
                controle.add(novo_v)
                novo_offspring.append(novo_v)
            offsprings[i] = novo_offspring
    return offsprings[0], offsprings[1]


def crossover_uniforme(
    genitor_1: List[int], genitor_2: List[int]
) -> Tuple[List[int], List[int]]:
    """
    Crossover Uniforme adaptado para TSP.
    """
    offspring_1, offspring_2 = genitor_1[:], genitor_2[:]
    genes_faltantes_1 = set(range(0, len(genitor_1)))
    genes_faltantes_2 = set(range(0, len(genitor_1)))

    for i in range(1, len(offspring_1) - 1):
        if random.random() < 0.5:
            if offspring_2[i] not in genes_faltantes_1:
                offspring_1[i] = genes_faltantes_1.pop()
            else:
                offspring_1[i] = offspring_2[i]
            genes_faltantes_1.add(offspring_1[i])
        if random.random() < 0.5:
            if offspring_1[i] not in genes_faltantes_2:
                offspring_2[i] = genes_faltantes_2.pop()
            else:
                offspring_2[i] = offspring_1[i]
            genes_faltantes_2.add(offspring_2[i])
    return offspring_1, offspring_2


def cruzamento(
    fn_crossover: Callable,
    genitores: List[Tuple],
    grafo_np: MatrizCusto,
    avaliador: AvaliadorCusto | None = None,
) -> List[Tuple[List[int], float]]:
    """
    Aplica operador de crossover a todos os pares de genitores e calcula o custo dos descendentes.
    """
    d = avaliador.d if avaliador is not None else preparar_matriz_custo(grafo_np)
    offsprings = []
    try:
        for g in genitores:
            genitor_1, genitor_2 = g
            off1, off2 = fn_crossover(genitor_1[0], genitor_2[0])
            custo1 = (
                avaliador.calcular_custo(off1)
                if avaliador is not None
                else calcular_custo(off1, d)
            )
            offsprings.append((off1, custo1))
            custo2 = (
                avaliador.calcular_custo(off2)
                if avaliador is not None
                else calcular_custo(off2, d)
            )
            offsprings.append((off2, custo2))
    except LimiteAvaliacoesExcedido:
        pass
    return offsprings


# ==============================================================================
# Operadores de Mutação
# ==============================================================================


def mutacao_inversao(
    cromossomos: List[Tuple[List[int], float]],
    probabilidade: float,
    grafo_np: MatrizCusto,
    avaliador: AvaliadorCusto | None = None,
) -> List[Tuple[List[int], float]]:
    """
    inverte a ordem de um segmento da rota com atualização O(1)
    """
    d = avaliador.d if avaliador is not None else preparar_matriz_custo(grafo_np)
    novos_cromossomos = []

    for idx, cromossomo_original_tuple in enumerate(cromossomos):
        rota_orig, custo_orig = cromossomo_original_tuple

        if random.random() < probabilidade:
            caminho = list(rota_orig)
            gene_1, gene_2 = random.sample(range(1, len(caminho) - 1), 2)
            gene_inicio = min(gene_1, gene_2)
            gene_fim = max(gene_1, gene_2)
            try:
                if custo_orig is not None:
                    delta = (
                        avaliador.delta_inversao(caminho, gene_inicio, gene_fim - 1)
                        if avaliador is not None
                        else delta_inversao(caminho, gene_inicio, gene_fim - 1, d)
                    )
                    novo_custo = float(custo_orig + delta)
                    caminho[gene_inicio:gene_fim] = reversed(
                        caminho[gene_inicio:gene_fim]
                    )
                else:
                    caminho[gene_inicio:gene_fim] = reversed(
                        caminho[gene_inicio:gene_fim]
                    )
                    novo_custo = (
                        avaliador.calcular_custo(caminho)
                        if avaliador is not None
                        else calcular_custo(caminho, d)
                    )
            except LimiteAvaliacoesExcedido:
                novos_cromossomos.extend(cromossomos[idx:])
                break
            novos_cromossomos.append((caminho, novo_custo))
        else:
            novos_cromossomos.append(cromossomo_original_tuple)

    return novos_cromossomos


def mutacao_swap(
    cromossomos: List[Tuple[List[int], float]],
    probabilidade: float,
    grafo_np: MatrizCusto,
    avaliador: AvaliadorCusto | None = None,
) -> List[Tuple[List[int], float]]:
    """
    troca aleatoriamente dois vértices da rota com atualização O(1)
    """
    d = avaliador.d if avaliador is not None else preparar_matriz_custo(grafo_np)
    novos_cromossomos = []

    for idx, cromossomo in enumerate(cromossomos):
        rota_orig, custo_orig = cromossomo

        if random.random() < probabilidade:
            caminho = list(rota_orig)
            gene_1, gene_2 = random.sample(range(1, len(caminho) - 1), 2)
            try:
                if custo_orig is not None:
                    delta = (
                        avaliador.delta_swap(caminho, gene_1, gene_2)
                        if avaliador is not None
                        else delta_swap(caminho, gene_1, gene_2, d)
                    )
                    novo_custo = float(custo_orig + delta)
                    caminho[gene_1], caminho[gene_2] = caminho[gene_2], caminho[gene_1]
                else:
                    caminho[gene_1], caminho[gene_2] = caminho[gene_2], caminho[gene_1]
                    novo_custo = (
                        avaliador.calcular_custo(caminho)
                        if avaliador is not None
                        else calcular_custo(caminho, d)
                    )
            except LimiteAvaliacoesExcedido:
                novos_cromossomos.extend(cromossomos[idx:])
                break
            novos_cromossomos.append((caminho, novo_custo))
        else:
            novos_cromossomos.append((list(rota_orig), custo_orig))

    return novos_cromossomos


# ==============================================================================
# Operadores de Renovação da População
# ==============================================================================


def renovacao_elitismo(
    populacao_atual: List[Tuple[List[int], float]],
    offspring: List[Tuple[List[int], float]],
    num_populacao: int,
) -> List[Tuple[List[int], float]]:
    """
    Renovação por Elitismo: mantém os num_populacao melhores indivíduos combinando
    a população atual e os descendentes.
    """
    pop = populacao_atual + offspring
    pop_ordenada = sorted(pop, key=lambda x: x[1])
    return pop_ordenada[:num_populacao]


def renovacao_torneio(
    populacao_atual: List[Tuple[List[int], float]],
    offspring: List[Tuple[List[int], float]],
    num_populacao: int,
) -> List[Tuple[List[int], float]]:
    """
    Renovação por Torneio: seleciona num_populacao indivíduos por mini-torneios de tamanho 3.
    """
    nova_populacao = []
    pop = populacao_atual + offspring
    while len(nova_populacao) < num_populacao:
        candidatos = random.choices(pop, k=3)
        escolhido = min(candidatos, key=lambda x: x[1])
        nova_populacao.append(escolhido)
    return nova_populacao


def renovacao_elitismo_parcial(
    populacao_atual: List[Tuple[List[int], float]],
    offspring: List[Tuple[List[int], float]],
    num_populacao: int,
    n_elite: int = 2,
    tamanho_torneio: int = 3,
) -> List[Tuple[List[int], float]]:
    """
    Elitismo parcial: preserva os n_elite melhores indivíduos e preenche
    o restante por torneio a partir dos demais candidatos.
    """
    if num_populacao <= 0:
        return []

    candidatos = populacao_atual + offspring
    if not candidatos:
        return []

    n_elite = max(0, min(n_elite, num_populacao, len(candidatos)))
    ordenados = sorted(candidatos, key=lambda x: x[1])

    # 1. Preserva a elite
    nova_populacao = [(list(rota), custo) for rota, custo in ordenados[:n_elite]]

    # 2. Restante dos candidatos para disputa
    restantes = ordenados[n_elite:]
    if not restantes:
        return nova_populacao[:num_populacao]

    while len(nova_populacao) < num_populacao:
        k = min(tamanho_torneio, len(restantes))
        competidores = random.sample(restantes, k=k)
        vencedor_rota, vencedor_custo = min(competidores, key=lambda x: x[1])
        nova_populacao.append((list(vencedor_rota), vencedor_custo))

    return nova_populacao


def roleta(
    populacao: List[Tuple[List[int], float]],
    offspring: List[Tuple[List[int], float]],
    num_populacao: int,
    verbose: bool = False,
) -> List[Tuple[List[int], float]]:
    """
    Renovação por Roleta proporcional ao fitness invertido.
    """
    pop_total = populacao + offspring
    somatorio_custo = sum(c[1] for c in pop_total)
    if somatorio_custo == 0:
        return pop_total[:num_populacao]

    values = [sol[1] / somatorio_custo for sol in pop_total]
    min_val = min(values)
    max_val = max(values)
    den = (max_val - min_val) if (max_val - min_val) > 0 else 1.0
    fitness = [(max_val - val) / den for val in values]

    if verbose:
        print("Custos:", [x[1] for x in pop_total])
        print("Fitness:", fitness)

    return random.choices(pop_total, weights=fitness, k=num_populacao)


# ==============================================================================
# Algoritmo Genético Principal
# ==============================================================================


def algoritmo_genetico(
    grafo: pd.DataFrame,
    populacao_inicial: List[Tuple[List[int], float]] | None = None,
    numero_geracoes: int | None = None,
    taxa_mutacao: float = GA_TAXA_MUTACAO,
    mutacao: Callable = mutacao_inversao,
    selecao: Callable = elitismo,
    cruzamento_fn: Callable = cruzamento,
    renovacao: Callable = renovacao_elitismo,
    crossover_operator: Callable = crossover_ox,
    n_avaliacoes: int = MAX_AVALIACOES,
    tamanho_populacao: int = GA_POP_SIZE,
    vertice_inicial: int = 1,
    proporcao_gulosas: float = GA_PROP_GREEDY,
    verbose: bool = False,
) -> List[Tuple[List[int], float]]:
    """
    Fluxo completo do Algoritmo Genético (GA).
    Se `populacao_inicial` for None, gera a população inicial dentro do
    orçamento de `n_avaliacoes` e do tempo de execução do algoritmo.
    Para ao atingir n_avaliacoes ou numero_geracoes (quando especificado).
    """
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
    arg_cruz = avaliador.d if cruzamento_fn is cruzamento else grafo_np
    arg_mut = avaliador.d if mutacao in (mutacao_inversao, mutacao_swap) else grafo_np

    # print(f"Tamanho da populacao: {len(populacao_atual)}")
    # print(f"taxa mutacao: {taxa_mutacao}")
    geracao = 0
    while not avaliador.esgotado:
        if numero_geracoes is not None and geracao >= numero_geracoes:
            break
        genitores = selecao(populacao_atual, len(populacao_atual))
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
        if offsprings:
            populacao_atual = renovacao(
                populacao_atual, offsprings, len(populacao_atual)
            )
        geracao += 1

    print(f"Numero de geracoes: {geracao}")
    return populacao_atual


def executar_problema(
    nome_problema: str,
    matriz: pd.DataFrame,
    cromossomos: List[Tuple[List[int], float]],
    num_execucoes: int = GA_NUM_EXECUCOES,
    num_geracoes: int | None = None,
    taxa_mutacao: float = GA_TAXA_MUTACAO,
    mutacao: Callable = mutacao_inversao,
    selecao: Callable = elitismo,
    cruzamento_fn: Callable = cruzamento,
    renovacao: Callable = renovacao_elitismo,
    crossover_operator: Callable = crossover_ox,
    n_avaliacoes: int = MAX_AVALIACOES,
    pasta_resultados: str = "resultados_genetico",
) -> Tuple[List[Tuple[List[int], float]], List[float]]:
    """
    Executa o GA repetidas vezes para um problema e salva o relatório em arquivo de texto.
    """
    os.makedirs(pasta_resultados, exist_ok=True)
    melhores = []
    tempos = []

    for _ in range(num_execucoes):
        inicio = time.perf_counter()
        resultado = algoritmo_genetico(
            grafo=matriz,
            populacao_inicial=cromossomos,
            numero_geracoes=num_geracoes,
            taxa_mutacao=taxa_mutacao,
            mutacao=mutacao,
            selecao=selecao,
            cruzamento_fn=cruzamento_fn,
            renovacao=renovacao,
            crossover_operator=crossover_operator,
            n_avaliacoes=n_avaliacoes,
        )
        fim = time.perf_counter()
        tempos.append(fim - inicio)
        melhores.append(min(resultado, key=lambda x: x[1]))

    melhores = sorted(melhores, key=lambda x: x[1])

    print(f"Resultados {nome_problema}:")
    print("Melhor solução geral --------")
    print(f"Caminho: {melhores[0][0]}")
    print(f"Custo: {melhores[0][1]}")
    print("---------------------------")
    print("Custo médio: ", sum(c for _, c in melhores) / len(melhores))
    print("Tempo médio: ", sum(tempos) / len(tempos))

    arquivo = os.path.join(pasta_resultados, f"resultado_{nome_problema}.txt")
    with open(arquivo, "w", encoding="utf-8") as f:
        f.write(f"RESULTADOS - {nome_problema}\n")
        f.write("CONFIGURAÇÃO:\n")
        f.write(f"  Número de execuções: {num_execucoes}\n")
        f.write(
            f"  Gerações por execução: "
            f"{num_geracoes if num_geracoes is not None else 'sem limite (por avaliações)'}\n"
        )
        f.write(f"  Máximo de avaliações: {n_avaliacoes}\n")
        f.write(f"  Taxa de mutação: {taxa_mutacao}\n")
        f.write(f"{'=' * 60}\nESTATÍSTICAS GERAIS\n{'=' * 60}\n")
        f.write(f"Melhor caminho encontrado: {melhores[0][0]}\n")
        f.write(f"Melhor custo encontrado: {melhores[0][1]:.2f}\n")
        f.write(f"Custo médio: {(sum(c for _, c in melhores) / len(melhores)):.2f}\n")
        f.write(f"Tempo médio: {(sum(tempos) / len(tempos)):.2f}s\n")
        f.write(f"Tempo total: {sum(tempos):.2f}s\n\n")
        f.write(f"{'=' * 60}\nTODAS SOLUÇÕES ENCONTRADAS\n{'=' * 60}\n")
        for idx, (rota, custo) in enumerate(melhores):
            f.write(f"\nTop {idx + 1} --------\n")
            f.write(f"Custo: {custo:.2f}\n")
            f.write(f"Rota: {rota}\n")
            f.write("---------------------------\n")

    print(f"Resultados salvos em: {arquivo}\n")
    return melhores, tempos
