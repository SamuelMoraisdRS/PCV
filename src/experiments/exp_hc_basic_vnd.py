"""
Experimento: Heurísticas Construtivas (VMP e IMB) com Basic-VND (Basic Variable Neighborhood Descent).
Correspondente às Células 33-35 do notebook PCV.ipynb.
"""

import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_RESULTS_DIR
from src.constructive import insercao_mais_barata, vizinho_mais_proximo
from src.data_loader import get_problem_instances
from src.local_search import aplicar_problema_basic_vnd, inversao, shift, swap


def executar_experimento_hc_basic_vnd(
    excel_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    salvar_csv: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list]]:
    """
    Executa heurísticas construtivas acopladas ao Basic-VND para todas as instâncias.

    Retorna:
    - df_detalhado: métricas completas para VMP+Basic-VND e IMB+Basic-VND
    - df_placar: tabela com os melhores resultados por problema
    - rotas_dict: rotas iniciais e rotas otimizadas
    """
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, problemas_mapeados, _ = get_problem_instances(excel_path)

    resultados_vmp = [None] * len(problemas_mapeados)
    resultados_vmp_busca_local = [None] * len(problemas_mapeados)
    resultados_imb = [None] * len(problemas_mapeados)
    resultados_imb_busca_local = [None] * len(problemas_mapeados)

    metricas_guloso_vnd = []
    heuristicas_bl = [swap, shift, inversao]

    if verbose:
        print(
            f"Iniciando Heurísticas Construtivas + Basic-VND ({len(problemas_mapeados)} instâncias)..."
        )

    for nome, grafo, idx in problemas_mapeados:
        # VMP + Basic-VND
        t0 = time.perf_counter()
        (
            rota_final_vmp,
            custo_final_vmp,
            rota_init_vmp,
            custo_init_vmp,
            contagens_vmp,
            reinicios_vmp,
        ) = aplicar_problema_basic_vnd(
            grafo, 1, vizinho_mais_proximo, heuristicas_bl, out=False
        )
        tempo_total_vmp = time.perf_counter() - t0

        resultados_vmp[idx] = rota_init_vmp
        resultados_vmp_busca_local[idx] = rota_final_vmp

        metricas_guloso_vnd.append(
            {
                "Problema": nome,
                "Heuristica Construtiva": "VMP",
                "Custo Inicial": custo_init_vmp,
                "Melhor Custo Final": custo_final_vmp,
                "Tempo de Execução (s)": tempo_total_vmp,
                "Execuções Swap": contagens_vmp.get("swap", 0),
                "Execuções Shift": contagens_vmp.get("shift", 0),
                "Execuções Inversao": contagens_vmp.get("inversao", 0),
                "Num. Reinícios": reinicios_vmp,
                "Melhor Rota": rota_final_vmp,
            }
        )

        # IMB + Basic-VND
        t0 = time.perf_counter()
        (
            rota_final_imb,
            custo_final_imb,
            rota_init_imb,
            custo_init_imb,
            contagens_imb,
            reinicios_imb,
        ) = aplicar_problema_basic_vnd(
            grafo, 1, insercao_mais_barata, heuristicas_bl, out=False
        )
        tempo_total_imb = time.perf_counter() - t0

        resultados_imb[idx] = rota_init_imb
        resultados_imb_busca_local[idx] = rota_final_imb

        metricas_guloso_vnd.append(
            {
                "Problema": nome,
                "Heuristica Construtiva": "IMB",
                "Custo Inicial": custo_init_imb,
                "Melhor Custo Final": custo_final_imb,
                "Tempo de Execução (s)": tempo_total_imb,
                "Execuções Swap": contagens_imb.get("swap", 0),
                "Execuções Shift": contagens_imb.get("shift", 0),
                "Execuções Inversao": contagens_imb.get("inversao", 0),
                "Num. Reinícios": reinicios_imb,
                "Melhor Rota": rota_final_imb,
            }
        )

    df_detalhado = pd.DataFrame(metricas_guloso_vnd)

    # Seleciona os melhores por problema
    idx_melhores = df_detalhado.groupby("Problema")["Melhor Custo Final"].idxmin()
    df_placar = df_detalhado.loc[idx_melhores].copy()
    df_placar["ID"] = df_placar["Problema"].str.extract(r"(\d+)").astype(int)
    df_placar = df_placar.sort_values(by="ID").reset_index(drop=True)
    colunas_vnd = ["ID"] + [col for col in df_placar.columns if col != "ID"]
    df_placar = df_placar[colunas_vnd]

    if salvar_csv:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        arquivo_timestamp = out_dir / f"resultados_hc_bvnd_{timestamp}.csv"
        arquivo_latest = out_dir / "resultados_hc_bvnd_latest.csv"

        arquivo_detalhado_timestamp = (
            out_dir / f"resultados_hc_bvnd_detalhado_{timestamp}.csv"
        )
        arquivo_detalhado_latest = out_dir / "resultados_hc_bvnd_detalhado_latest.csv"
        df_placar.to_csv(arquivo_timestamp, index=False)
        df_placar.to_csv(arquivo_latest, index=False)
        df_detalhado.to_csv(arquivo_detalhado_timestamp, index=False)
        df_detalhado.to_csv(arquivo_detalhado_latest, index=False)
        if verbose:
            print("Resultados salvos em: ")
            print(f"- {arquivo_timestamp}")
            print(f"- {arquivo_detalhado_timestamp}")

    rotas_dict = {
        "resultados_vmp": resultados_vmp,
        "resultados_vmp_busca_local": resultados_vmp_busca_local,
        "resultados_imb": resultados_imb,
        "resultados_imb_busca_local": resultados_imb_busca_local,
    }

    return df_detalhado, df_placar, rotas_dict


# Alias retrocompatível
executar_experimento_hc_vnd = executar_experimento_hc_basic_vnd


if __name__ == "__main__":
    df_detalhado, df_placar, _ = executar_experimento_hc_basic_vnd()
    print("\n--- Placar Heurísticas Construtivas + Basic-VND ---")
    print(
        df_placar[
            [
                "ID",
                "Problema",
                "Heuristica Construtiva",
                "Custo Inicial",
                "Melhor Custo Final",
                "Num. Reinícios",
                "Tempo de Execução (s)",
            ]
        ]
    )
