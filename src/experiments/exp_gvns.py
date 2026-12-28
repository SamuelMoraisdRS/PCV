"""
Experimento: General Variable Neighborhood Search (GVNS).
Constrói uma solução inicial gulosa aleatorizada (LRCAlpha) e refina com GVNS
até atingir o orçamento global de 1.000.000 de avaliações.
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
from src.metaheuristics.gvns import gvns


def executar_experimento_gvns(
    seeds: List[int] | None = None,
    alvos_ids: List[int] | None = None,
    alpha: float | None = None,
    k_max: int | None = None,
    max_iter_sem_melhoria: int | None = None,
    n_avaliacoes: int | None = None,
    excel_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    salvar_csv: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Aplica o algoritmo GVNS (com inicialização gulosa aleatorizada) para as instâncias selecionadas.

    Parâmetros:
    - seeds: lista de sementes aleatórias (padrão: 20 sementes de 1000 a 1019).
    - alvos_ids: lista de IDs (1 a 12) a serem executados. Se None, executa todos os 12.
    - alpha: parâmetro alpha da LRC para construção da solução inicial.
    """
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if seeds is None:
        seeds = list(SEEDS)

    instancias_problema, _, mapeamento_problemas = get_problem_instances(excel_path)
    nome_por_id = {
        (item[2] + 1): item[0] for item in instancias_problema if len(item) >= 3
    }

    resultados_gvns: Dict[int, Dict] = {}

    for id_problema in sorted(mapeamento_problemas.keys()):
        if alvos_ids is not None and id_problema not in alvos_ids:
            continue

        grafo_atual = mapeamento_problemas[id_problema]
        grafo_np = grafo_atual.to_numpy()
        nome_instancia = nome_por_id.get(id_problema, f"problema_{id_problema}")

        resultados_gvns[id_problema] = {
            "Nome": nome_instancia,
            "custos": [],
            "tempos": [],
            "melhor_rota": None,
            "melhor_custo": float("inf"),
        }

        if verbose:
            alpha_info = f" (alpha={alpha})" if alpha is not None else ""
            print(
                f"\nExecutando GVNS{alpha_info} para o Problema ID {id_problema} ({nome_instancia}) com {len(seeds)} seeds..."
            )

        gvns_kwargs = {}
        if alpha is not None:
            gvns_kwargs["alpha"] = alpha
        if k_max is not None:
            gvns_kwargs["k_max"] = k_max
        if max_iter_sem_melhoria is not None:
            gvns_kwargs["max_iter_sem_melhoria"] = max_iter_sem_melhoria
        if n_avaliacoes is not None:
            gvns_kwargs["n_avaliacoes"] = n_avaliacoes

        for seed in seeds:
            t0 = time.perf_counter()
            rota_gvns, custo_gvns = gvns(
                grafo_np=grafo_np,
                seed=seed,
                verbose=False,
                **gvns_kwargs,
            )
            tempo_exec = time.perf_counter() - t0

            resultados_gvns[id_problema]["custos"].append(custo_gvns)
            resultados_gvns[id_problema]["tempos"].append(tempo_exec)

            if custo_gvns < resultados_gvns[id_problema]["melhor_custo"]:
                resultados_gvns[id_problema]["melhor_custo"] = custo_gvns
                resultados_gvns[id_problema]["melhor_rota"] = rota_gvns

            if verbose:
                print(
                    f"  Seed {seed} concluída em {tempo_exec:.3f}s | Custo: {custo_gvns:.2f}"
                )

    linhas_tabela_gvns = []
    for id_problema in sorted(resultados_gvns.keys()):
        dados = resultados_gvns[id_problema]
        custos = np.array(dados["custos"])
        tempos = np.array(dados["tempos"])

        melhor_custo = float(custos.min()) if len(custos) > 0 else 0.0
        freq_melhor = (
            int(np.sum(np.isclose(custos, melhor_custo))) if len(custos) > 0 else 0
        )

        linhas_tabela_gvns.append(
            {
                "ID": id_problema,
                "Instância": dados["Nome"],
                "GVNS Custo Médio": f"{custos.mean():.2f} ± {custos.std():.2f}",
                "GVNS Melhor Custo": f"{melhor_custo:.2f}",
                "GVNS Freq. Melhor": f"{freq_melhor}x",
                "GVNS Tempo Médio (s)": f"{tempos.mean():.3f}s",
                "Melhor Rota Encontrada": dados["melhor_rota"],
            }
        )

    df_comparativo_gvns = pd.DataFrame(linhas_tabela_gvns)

    if salvar_csv:
        csv_path = out_dir / "resultados_experimentais_gvns.csv"
        df_comparativo_gvns.to_csv(csv_path, index=False)
        if verbose:
            print(f"\nResultados GVNS salvos em: {csv_path}")

    return df_comparativo_gvns


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executa o experimento GVNS.")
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
        "--quick",
        action="store_true",
        help="Execução rápida de teste (instâncias 11 e 12 com 2 seeds)",
    )
    args = parser.parse_args()

    alvos = [11, 12] if args.quick else args.instances
    s = [1000, 1001] if args.quick else args.seeds

    df_res = executar_experimento_gvns(alvos_ids=alvos, seeds=s)
    print("\n--- Resultados Experimentais GVNS ---")
    print(
        df_res[
            [
                "ID",
                "Instância",
                "GVNS Custo Médio",
                "GVNS Melhor Custo",
                "GVNS Tempo Médio (s)",
            ]
        ]
    )
