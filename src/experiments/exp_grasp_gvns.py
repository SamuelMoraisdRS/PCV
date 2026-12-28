"""
Experimento: Híbrido GRASP + GVNS.
Constrói soluções iniciais com GRASP clássico (LRCAlpha) e refina cada uma
com GVNS até atingir o orçamento global de 1.000.000 de avaliações.
"""

from typing import Dict, List
from pathlib import Path
import argparse
import sys
import time
import numpy as np
import pandas as pd

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_RESULTS_DIR, SEEDS
from src.data_loader import get_problem_instances
from src.metaheuristics.grasp_gvns import grasp_gvns


def executar_experimento_grasp_gvns(
    seeds: List[int] | None = None,
    alvos_ids: List[int] | None = None,
    alpha: float | None = None,
    k_max: int | None = None,
    n_reinicios: int | None = None,
    max_iter: int | None = None,
    n_avaliacoes: int | None = None,
    excel_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    salvar_csv: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Executa o algoritmo híbrido Multi-start GRASP + GVNS para as instâncias selecionadas.
    """
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Lista de instancias recebida: {alvos_ids}")
    if seeds is None:
        seeds = list(SEEDS)

    grasp_gvns_kwargs = {}
    if alpha is not None:
        grasp_gvns_kwargs["alpha"] = alpha
    if k_max is not None:
        grasp_gvns_kwargs["k_max"] = k_max
    if n_reinicios is not None:
        grasp_gvns_kwargs["n_reinicios"] = n_reinicios
    if max_iter is not None:
        grasp_gvns_kwargs["max_iter_sem_melhoria"] = max_iter
    if n_avaliacoes is not None:
        grasp_gvns_kwargs["n_avaliacoes"] = n_avaliacoes

    instancias_problema, _, mapeamento_problemas = get_problem_instances(excel_path)
    nome_por_id = {
        (item[2] + 1): item[0] for item in instancias_problema if len(item) >= 3
    }

    resultados: Dict[int, Dict] = {}

    for id_problema in sorted(mapeamento_problemas.keys()):
        if alvos_ids is not None and id_problema not in alvos_ids:
            continue

        grafo_atual = mapeamento_problemas[id_problema]
        grafo_np = grafo_atual.to_numpy()
        nome_instancia = nome_por_id.get(id_problema, f"problema_{id_problema}")

        resultados[id_problema] = {
            "Nome": nome_instancia,
            "custos": [],
            "tempos": [],
            "melhor_rota": None,
            "melhor_custo": float("inf"),
        }

        if verbose:
            alpha_info = f" (alpha={alpha})" if alpha is not None else ""
            print(
                f"\nExecutando GRASP+GVNS{alpha_info} para o Problema ID {id_problema} "
                f"({nome_instancia}) com {len(seeds)} seeds..."
            )

        for seed in seeds:
            t0 = time.perf_counter()
            rota_res, custo_res = grasp_gvns(
                grafo_np=grafo_np,
                seed=seed,
                verbose=verbose,
                **grasp_gvns_kwargs,
            )
            tempo_exec = time.perf_counter() - t0

            resultados[id_problema]["custos"].append(custo_res)
            resultados[id_problema]["tempos"].append(tempo_exec)

            if custo_res < resultados[id_problema]["melhor_custo"]:
                resultados[id_problema]["melhor_custo"] = custo_res
                resultados[id_problema]["melhor_rota"] = rota_res

            if verbose:
                print(
                    f"  Seed {seed} concluída em {tempo_exec:.3f}s | Custo: {custo_res:.2f}"
                )

    linhas = []
    for id_problema in sorted(resultados.keys()):
        dados = resultados[id_problema]
        custos = np.array(dados["custos"])
        tempos = np.array(dados["tempos"])
        melhor_custo = float(custos.min()) if len(custos) > 0 else 0.0
        freq_melhor = (
            int(np.sum(np.isclose(custos, melhor_custo))) if len(custos) > 0 else 0
        )

        linhas.append(
            {
                "ID": id_problema,
                "Instância": dados["Nome"],
                "Alpha": alpha,
                "GRASP+GVNS Custo Médio": f"{custos.mean():.2f} ± {custos.std():.2f}",
                "GRASP+GVNS Melhor Custo": f"{melhor_custo:.2f}",
                "GRASP+GVNS Freq. Melhor": f"{freq_melhor}x",
                "GRASP+GVNS Tempo Médio (s)": f"{tempos.mean():.3f}s",
                "Melhor Rota Encontrada": dados["melhor_rota"],
            }
        )

    df_res = pd.DataFrame(linhas)

    if salvar_csv:
        csv_path = out_dir / "resultados_experimentais_grasp_gvns.csv"
        df_res.to_csv(csv_path, index=False)
        if verbose:
            print(f"\nResultados GRASP+GVNS salvos em: {csv_path}")

    return df_res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executa o experimento GRASP+GVNS.")
    parser.add_argument(
        "--instances",
        type=int,
        nargs="+",
        default=None,
        help="IDs das instâncias alvo (ex: 11 12)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Lista de seeds personalizadas",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="Parâmetro alpha da LRC do GRASP (padrão: definido na metaheurística)",
    )
    parser.add_argument(
        "--n-reinicios",
        type=int,
        default=None,
        help="Número de reinícios do multi-start (padrão: definido na metaheurística)",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Limite de iterações sem melhoria do GVNS por restart (padrão: definido na metaheurística)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Execução rápida de teste (instâncias 11 e 12 com 2 seeds)",
    )
    args = parser.parse_args()

    alvos = [11, 12] if args.quick else args.instances
    s = [1000, 1001] if args.quick else args.seeds

    df_res = executar_experimento_grasp_gvns(
        alvos_ids=alvos,
        seeds=s,
        alpha=args.alpha,
        n_reinicios=args.n_reinicios,
        max_iter=args.max_iter,
    )
    print("\n--- Resultados Experimentais GRASP+GVNS ---")
    print(
        df_res[
            [
                "ID",
                "Instância",
                "Alpha",
                "GRASP+GVNS Custo Médio",
                "GRASP+GVNS Melhor Custo",
                "GRASP+GVNS Tempo Médio (s)",
            ]
        ]
    )
