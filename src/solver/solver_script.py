from pathlib import Path
import sys

from ortools.sat.python import cp_model

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_EXCEL_PATH
from src.cost import preparar_matriz_custo
from src.data_loader import get_problem_instances


def resolver_tsp_cpsat(matriz_custos, time_limit=60):
    """
    Resolve o TSP para uma matriz de custos usando CP-SAT.
    Retorna (custo_otimo, tour) ou (None, None) se não encontrar solução.
    """
    n = len(matriz_custos)
    model = cp_model.CpModel()

    # Variáveis binárias: x[i][j] = 1 se o arco (i, j) for usado
    x = {}
    for i in range(n):
        for j in range(n):
            if i != j:
                x[(i, j)] = model.new_bool_var(f"x_{i}_{j}")

    # Restrição de circuito: cada nó tem exatamente uma aresta de entrada e uma de saída
    # e forma um único ciclo (o AddCircuit já garante a eliminação de subcircuitos)
    arcs = []
    for i in range(n):
        for j in range(n):
            if i != j:
                arcs.append((i, j, x[(i, j)]))

    model.add_circuit(arcs)

    # Função objetivo: minimizar a soma dos custos das arestas selecionadas
    model.minimize(
        sum(
            matriz_custos[i][j] * x[(i, j)]
            for i in range(n)
            for j in range(n)
            if i != j
        )
    )

    # Configuração do solver
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers = 4  # ajuste conforme os núcleos do seu i5

    status = solver.solve(model)

    # COnsiderando apenas solucao otima
    if status == cp_model.OPTIMAL:
        tour = []
        # Reconstrói o tour a partir das arestas com valor 1
        adj = {}
        for i in range(n):
            for j in range(n):
                if i != j and solver.value(x[(i, j)]) == 1:
                    adj[i] = j
        # Segue o tour a partir do nó 0
        atual = 0
        for _ in range(n):
            tour.append(atual)
            atual = adj[atual]
        return solver.objective_value, tour
    else:
        return None, None


if __name__ == "__main__":
    instancias_todas, _, _ = get_problem_instances(DEFAULT_EXCEL_PATH)

    instancias = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

    alvos_inst = [inst for inst in instancias_todas if (inst[2] + 1) in instancias]

    for nome, df, idx in alvos_inst:
        matriz_custos = preparar_matriz_custo(df.to_numpy())
        custo_otimo, tour = resolver_tsp_cpsat(matriz_custos, time_limit=80000)
        print(f"Instância {idx + 1} ({nome}):")
        if tour is not None:
            print(f"  Custo ótimo: {custo_otimo}")
            print(f"  Tour: {[i + 1 for i in tour]}")  # 1-based
        else:
            print("  Nenhuma solução encontrada dentro do tempo limite.")
