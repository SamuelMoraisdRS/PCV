"""
Experimento: Comparativo entre Algoritmo Genético (GA) e Algoritmo Memético+VND (AM).
Correspondente às Células 80-84 do notebook PCV.ipynb.

Gera:
- resultados_comparativo_ga_memetico.csv
- resultados_individuais_ga.csv
- resultados_individuais_memetico.csv
"""

from typing import Dict, List, Tuple
from pathlib import Path
import argparse
import sys
import time
import random
import numpy as np
import pandas as pd

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_RESULTS_DIR, SEEDS
from src.data_loader import get_problem_instances
from src.wrappers import m_ga, m_memetico


def executar_experimento_ga_memetico(
    instancias_selecionadas: List[Tuple[str, pd.DataFrame, int]] | None = None,
    seeds: List[int] | None = None,
    rotas_dict: Dict[str, List] | None = None,
    excel_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    salvar_csv: bool = True,
    verbose: bool = True,
) -> Tuple[Dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Executa experimentação comparativa completa entre GA e Algoritmo Memético+VND
    através de sementes aleatórias para as instâncias especificadas.

    Retorna:
        resultados: Dicionário com resultados e melhores soluções.
        df_comparativo: Resumo estatístico comparativo entre os algoritmos.
        df_resultados_ga: Resultados individuais de cada execução do GA.
        df_resultados_memetico: Resultados individuais de cada execução do Memético+VND.
    """

    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if seeds is None:
        seeds = list(SEEDS)

    instancias_todas, _, _ = get_problem_instances(excel_path)
    instancias = instancias_selecionadas or instancias_todas
    _ = rotas_dict  # mantido por compatibilidade de assinatura

    resultados = {}

    # Listas para armazenar os resultados individuais de cada execução.
    resultados_individuais_ga = []
    resultados_individuais_memetico = []

    for tag, matriz, idx in instancias:
        if verbose:
            print("\n==================================================")
            print(
                f"Executando Instância {tag} (ID {idx + 1}) com {len(seeds)} seeds..."
            )
            print("==================================================")

        resultados[tag] = {
            "GA": {
                "custos": [],
                "tempos": [],
                "melhor_rota": None,
                "melhor_custo": float("inf"),
            },
            "Memético": {
                "custos": [],
                "tempos": [],
                "melhor_rota": None,
                "melhor_custo": float("inf"),
            },
        }

        for s_idx, seed in enumerate(seeds):
            # --------------------------------------------------
            # Algoritmo Genético (geração da população contabilizada)
            # --------------------------------------------------
            np.random.seed(seed)
            random.seed(seed)

            t0 = time.perf_counter()
            melhor_ind_ga = m_ga(matriz)
            tempo_ga = time.perf_counter() - t0

            custo_ga = float(melhor_ind_ga[1])
            rota_ga = melhor_ind_ga[0]

            resultados[tag]["GA"]["custos"].append(custo_ga)
            resultados[tag]["GA"]["tempos"].append(tempo_ga)

            # Armazena o resultado individual do GA.
            resultados_individuais_ga.append(
                {"Instância": tag, "Seed": seed, "Valor da Função Objetivo": custo_ga}
            )

            if custo_ga < resultados[tag]["GA"]["melhor_custo"]:
                resultados[tag]["GA"]["melhor_custo"] = custo_ga
                resultados[tag]["GA"]["melhor_rota"] = rota_ga

            # --------------------------------------------------
            # Algoritmo Memético (geração da população contabilizada)
            # --------------------------------------------------
            np.random.seed(seed)
            random.seed(seed)

            t0 = time.perf_counter()
            melhor_ind_mem = m_memetico(matriz, verbose=False)
            tempo_mem = time.perf_counter() - t0

            custo_mem = float(melhor_ind_mem[1])
            rota_mem = melhor_ind_mem[0]

            resultados[tag]["Memético"]["custos"].append(custo_mem)
            resultados[tag]["Memético"]["tempos"].append(tempo_mem)

            # Armazena o resultado individual do Memético.
            resultados_individuais_memetico.append(
                {"Instância": tag, "Seed": seed, "Valor da Função Objetivo": custo_mem}
            )

            if custo_mem < resultados[tag]["Memético"]["melhor_custo"]:
                resultados[tag]["Memético"]["melhor_custo"] = custo_mem
                resultados[tag]["Memético"]["melhor_rota"] = rota_mem

            if verbose:
                print(
                    f"Seed {seed} ({s_idx + 1}/{len(seeds)}) | "
                    f"GA Custo: {custo_ga:.2f} ({tempo_ga:.3f}s) | "
                    f"Memético+VND Custo: {custo_mem:.2f} ({tempo_mem:.3f}s)"
                )

    # --------------------------------------------------
    # Criação dos DataFrames de resultados individuais
    # --------------------------------------------------

    df_resultados_ga = pd.DataFrame(resultados_individuais_ga)

    df_resultados_memetico = pd.DataFrame(resultados_individuais_memetico)

    # --------------------------------------------------
    # Análise Estatística
    # --------------------------------------------------

    linhas_tabela = []

    for tag, _, _ in instancias:
        ga_custos = np.array(resultados[tag]["GA"]["custos"])
        mem_custos = np.array(resultados[tag]["Memético"]["custos"])

        ga_tempos = np.array(resultados[tag]["GA"]["tempos"])
        mem_tempos = np.array(resultados[tag]["Memético"]["tempos"])

        ga_melhor_valor = float(ga_custos.min()) if len(ga_custos) > 0 else 0.0
        mem_melhor_valor = float(mem_custos.min()) if len(mem_custos) > 0 else 0.0

        ga_freq = (
            int(np.sum(np.isclose(ga_custos, ga_melhor_valor)))
            if len(ga_custos) > 0
            else 0
        )

        mem_freq = (
            int(np.sum(np.isclose(mem_custos, mem_melhor_valor)))
            if len(mem_custos) > 0
            else 0
        )

        # Comparação pareada entre as execuções.
        vitorias_ga = int(np.sum(ga_custos < mem_custos))
        vitorias_mem = int(np.sum(mem_custos < ga_custos))
        empates = int(np.sum(ga_custos == mem_custos))

        linhas_tabela.append(
            {
                "Instância": tag,
                "GA Custo Médio": f"{ga_custos.mean():.2f} ± {ga_custos.std():.2f}",
                "Memético+VND Custo Médio": f"{mem_custos.mean():.2f} ± {mem_custos.std():.2f}",
                "GA Melhor": f"{ga_melhor_valor:.2f}",
                "GA Freq. Melhor": f"{ga_freq}x",
                "Memético+VND Melhor": f"{mem_melhor_valor:.2f}",
                "Memético+VND Freq. Melhor": f"{mem_freq}x",
                "GA Tempo Médio (s)": f"{ga_tempos.mean():.3f}s",
                "Memético+VND Tempo Médio (s)": f"{mem_tempos.mean():.3f}s",
                "Vitórias (GA/Mem/Empate)": (
                    f"{vitorias_ga} / {vitorias_mem} / {empates}"
                ),
            }
        )

    df_comparativo = pd.DataFrame(linhas_tabela)

    # --------------------------------------------------
    # Salvamento dos resultados
    # --------------------------------------------------

    if salvar_csv:
        # Resumo estatístico comparativo.
        csv_path = out_dir / "resultados_comparativo_ga_memetico.csv"
        df_comparativo.to_csv(csv_path, index=False)

        # Resultados individuais do Algoritmo Genético.
        csv_ga_path = out_dir / "resultados_individuais_ga.csv"
        df_resultados_ga.to_csv(csv_ga_path, index=False)

        # Resultados individuais do Algoritmo Memético.
        csv_mem_path = out_dir / "resultados_individuais_memetico.csv"
        df_resultados_memetico.to_csv(csv_mem_path, index=False)

        if verbose:
            print("\n==================================================")
            print("ARQUIVOS DE RESULTADOS SALVOS")
            print("==================================================")
            print(f"Resumo comparativo: {csv_path}")
            print(f"Resultados individuais GA: {csv_ga_path}")
            print(f"Resultados individuais Memético+VND: {csv_mem_path}")

    return (resultados, df_comparativo, df_resultados_ga, df_resultados_memetico)


# --------------------------------------------------
# Execução direta do experimento
# --------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Executa o experimento comparativo GA vs Memético+VND."
    )

    parser.add_argument(
        "--tags",
        type=str,
        nargs="+",
        default=None,
        help="Tags das instâncias alvo (ex: km_6 min_6)",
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
        help="Execução rápida de teste (instâncias km_6 e min_6 com 2 seeds)",
    )

    args = parser.parse_args()

    instancias_todas, _, _ = get_problem_instances()

    if args.quick:
        alvos = [inst for inst in instancias_todas if inst[0] in ["km_6", "min_6"]]

        s = [1000, 1001]

    elif args.tags:
        alvos = [inst for inst in instancias_todas if inst[0] in args.tags]

        s = args.seeds or list(SEEDS)

    else:
        alvos = instancias_todas
        s = args.seeds or list(SEEDS)

    (resultados, df_comp, df_ga, df_memetico) = executar_experimento_ga_memetico(
        instancias_selecionadas=alvos, seeds=s
    )

    print("\n--- Tabela Comparativa GA x Memético+VND ---")

    print(
        df_comp[
            [
                "Instância",
                "GA Melhor",
                "Memético+VND Melhor",
                "GA Custo Médio",
                "Memético+VND Custo Médio",
                "Vitórias (GA/Mem/Empate)",
            ]
        ]
    )

    print("\n--- Resultados Individuais do GA ---")
    print(df_ga)

    print("\n--- Resultados Individuais do Memético+VND ---")
    print(df_memetico)
