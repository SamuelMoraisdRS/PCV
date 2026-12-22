"""
Experimento: General Variable Neighborhood Search (GVNS).
Correspondente às Células 36-37 do notebook PCV.ipynb.
"""

from typing import Dict, List
from pathlib import Path
import ast
import argparse
import sys
import time
import numpy as np
import pandas as pd

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_RESULTS_DIR, SEEDS, GVNS_K_MAX, MAX_AVALIACOES
from src.data_loader import get_problem_instances
from src.local_search import swap, shift, inversao, busca_local_pipe_vnd
from src.metaheuristics.gvns import gvns, swap_random, shift_random, inversao_random
from src.experiments.exp_hc_bl import executar_experimento_hc_bl


def executar_experimento_gvns(
    df_placar_hc_bl: pd.DataFrame | None = None,
    seeds: List[int] | None = None,
    alvos_ids: List[int] | None = None,
    k_max: int = GVNS_K_MAX,
    max_iter_sem_melhoria: int | None = None,
    n_avaliacoes: int = MAX_AVALIACOES,
    excel_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    salvar_csv: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Aplica o algoritmo GVNS a partir das melhores soluções do pipeline HC + BLs.

    Parâmetros:
    - df_placar_hc_bl: DataFrame gerado por exp_hc_bl. Se None, tenta carregar o último CSV ou calcula.
    - seeds: lista de sementes aleatórias (padrão: 20 sementes de 1000 a 1019).
    - alvos_ids: lista de IDs (1 a 12) a serem executados. Se None, executa todos os 12.
    """
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if seeds is None:
        seeds = list(SEEDS)

    # Obter instâncias e mapeamento
    _, _, mapeamento_problemas = get_problem_instances(excel_path)

    # Obter placar HC+BL se não fornecido
    if df_placar_hc_bl is None:
        latest_csv = out_dir / "resultados_construtivos_BLs_latest.csv"
        if latest_csv.exists():
            df_placar_hc_bl = pd.read_csv(latest_csv)
            # Converter coluna Melhor Rota de string para lista se necessário
            if isinstance(df_placar_hc_bl["Melhor Rota"].iloc[0], str):
                df_placar_hc_bl["Melhor Rota"] = df_placar_hc_bl["Melhor Rota"].apply(
                    ast.literal_eval
                )
        else:
            _, df_placar_hc_bl, _ = executar_experimento_hc_bl(
                excel_path=excel_path,
                output_dir=out_dir,
                salvar_csv=True,
                verbose=verbose,
            )

    buscas_locais_perturbacao = [swap_random, shift_random, inversao_random]
    heuristicas_busca_local = [swap, shift, inversao]

    resultados_gvns: Dict[int, Dict] = {}

    for _, row in df_placar_hc_bl.iterrows():
        id_problema = int(row["ID"])
        if alvos_ids is not None and id_problema not in alvos_ids:
            continue

        nome_instancia = row["Problema"]
        rota_inicial = row["Melhor Rota"]
        if isinstance(rota_inicial, str):
            rota_inicial = ast.literal_eval(rota_inicial)
        custo_inicial = float(row["Melhor Custo Final"])

        grafo_atual = mapeamento_problemas.get(id_problema)
        if grafo_atual is None:
            if verbose:
                print(f"Aviso: ID {id_problema} não encontrado no mapeamento.")
            continue

        grafo_np = grafo_atual.to_numpy()

        resultados_gvns[id_problema] = {
            "Nome": nome_instancia,
            "custos": [],
            "tempos": [],
            "melhor_rota": None,
            "melhor_custo": float("inf"),
        }

        if verbose:
            print(
                f"\nExecutando GVNS para o Problema ID {id_problema} ({nome_instancia}) com {len(seeds)} seeds..."
            )

        for seed in seeds:
            t0 = time.perf_counter()
            rota_gvns, custo_gvns = gvns(
                solucao_inicial=rota_inicial,
                custo_inicial=custo_inicial,
                buscas_locais_perturbacao=buscas_locais_perturbacao,
                vnd=busca_local_pipe_vnd,
                heuristicas_busca_local=heuristicas_busca_local,
                grafo_np=grafo_np,
                seed=seed,
                k_max=k_max,
                max_iter_sem_melhoria=max_iter_sem_melhoria,
                n_avaliacoes=n_avaliacoes,
                verbose=verbose,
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
