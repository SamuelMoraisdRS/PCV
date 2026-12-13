"""
Constructive Heuristics for the Traveling Salesperson Problem (PCV).
Includes:
- Vizinho Mais Próximo (VMP / Nearest Neighbor)
- Inserção Mais Barata (IMB / Cheapest Insertion)
"""

from typing import List, Tuple
import math
import pandas as pd

from src.cost import calcular_custo


def vizinho_mais_proximo(
    grafo: pd.DataFrame, vertice_inicial: int = 1
) -> Tuple[List[int], float]:
    """
    Heurística Construtiva do Vizinho Mais Próximo (VMP).
    Constrói uma rota iniciando em vertice_inicial escolhendo a cada passo
    o vértice não visitado mais próximo.
    """
    vertices_nao_visitados = set(grafo.index)
    percurso = [vertice_inicial]
    vertices_nao_visitados.remove(vertice_inicial - 1)
    dist_total = 0.0
    v_atual = vertice_inicial

    while len(vertices_nao_visitados) > 0:
        # Obtém o índice do vértice com menor custo a partir do vértice atual
        idx_vizinho_mais_proximo = (
            grafo[v_atual].loc[list(vertices_nao_visitados)].idxmin(skipna=True)
        )
        prox = int(idx_vizinho_mais_proximo) + 1
        dist_total += float(grafo[v_atual][idx_vizinho_mais_proximo])
        percurso.append(prox)
        v_atual = prox
        vertices_nao_visitados.remove(idx_vizinho_mais_proximo)

    dist_total += float(grafo[v_atual][vertice_inicial - 1])
    percurso.append(vertice_inicial)
    return percurso, dist_total


def insercao_mais_barata(
    grafo: pd.DataFrame, vertice_inicial: int = 1
) -> Tuple[List[int], float]:
    """
    Heurística Construtiva da Inserção Mais Barata (IMB).
    Inicia com um subciclo de 2 vértices e insere iterativamente o vértice
    que causa o menor aumento de custo no ciclo.
    """
    vertices_restantes = set(grafo.index)
    vertices_restantes.remove(vertice_inicial - 1)

    # Vértice mais próximo ao inicial (excluindo o próprio inicial)
    v_mais_proximo = int(grafo[vertice_inicial].loc[list(vertices_restantes)].idxmin())

    # Ciclo inicial
    rota = [vertice_inicial, v_mais_proximo + 1, vertice_inicial]
    vertices_restantes.remove(v_mais_proximo)
    vertices_inseridos = {vertice_inicial - 1, v_mais_proximo}

    while vertices_restantes:
        # Seleciona o vértice de 'vertices_restantes' com menor distância a algum já inserido
        r = int(
            grafo[list(vertices_restantes)]
            .iloc[list(vertices_inseridos)]
            .min()
            .idxmin()
        )

        melhor_custo_insercao = math.inf
        melhor_posicao_insercao = None

        for i in range(1, len(rota) - 1):
            u, v = rota[i] - 1, rota[i + 1] - 1
            custo = grafo[u + 1][r] + grafo[r + 1][v] - grafo[u + 1][v]
            if custo < melhor_custo_insercao:
                melhor_custo_insercao = custo
                melhor_posicao_insercao = i

        rota.insert(melhor_posicao_insercao + 1, r + 1)
        vertices_restantes.remove(r)
        vertices_inseridos.add(r)

    custo_final = calcular_custo(rota, grafo.to_numpy())
    return rota, custo_final
