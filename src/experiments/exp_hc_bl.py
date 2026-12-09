"""
Experimento: Heurísticas Construtivas (VMP e IMB) + Buscas Locais Sequenciais (Swap, Shift, Inversão).
Correspondente às Células 30-32 do notebook PCV.ipynb.
"""

from typing import Dict, List, Tuple
from datetime import datetime
from pathlib import Path
import sys
import time
import pandas as pd

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_RESULTS_DIR
from src.data_loader import get_problem_instances
from src.constructive import vizinho_mais_proximo, insercao_mais_barata
from src.local_search import swap, shift, inversao, aplicar_problema_pipe_vnd


def executar_experimento_hc_bl(
    excel_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    salvar_csv: bool = True,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, List]]:
    """
    Executa o pipeline determinístico sequencial de VMP e IMB com Pipe-VND para buscas locais.

    Retorna:
    - df_detalhado: tabela completa com execuções de VMP e IMB para todas as 12 instâncias
    - df_placar: tabela com a melhor heurística construtiva para cada instância
    - rotas_dict: dicionário contendo arrays de rotas iniciais e pós-busca local
    """
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, problemas_mapeados, _ = get_problem_instances(excel_path)

    resultados_vmp = [None] * len(problemas_mapeados)
    resultados_vmp_busca_local = [None] * len(problemas_mapeados)
    resultados_imb = [None] * len(problemas_mapeados)
    resultados_imb_busca_local = [None] * len(problemas_mapeados)

    metricas_guloso = []
    heuristicas_bl = [swap, shift, inversao]

    if verbose:
        print(
            f"Iniciando Heurísticas Construtivas + Buscas Locais ({len(problemas_mapeados)} instâncias)..."
        )

    for nome, grafo, idx in problemas_mapeados:
        grafo_np = grafo.to_numpy()

        # VMP + BLs
        t0 = time.perf_counter()
        (
            rota_final_vmp,
            custo_final_vmp,
            rota_init_vmp,
            custo_init_vmp,
            contagens_vmp,
        ) = aplicar_problema_pipe_vnd(
            grafo, 1, vizinho_mais_proximo, heuristicas_bl, grafo_np
        )
        tempo_total_vmp = time.perf_counter() - t0

        resultados_vmp[idx] = rota_init_vmp
        resultados_vmp_busca_local[idx] = rota_final_vmp

        metricas_guloso.append(
            {
                "Problema": nome,
                "Heuristica Construtiva": "VMP",
                "Custo Inicial": custo_init_vmp,
                "Melhor Custo Final": custo_final_vmp,
                "Tempo de Execução (s)": tempo_total_vmp,
                "Execuções Swap": contagens_vmp.get("swap", 0),
                "Execuções Shift": contagens_vmp.get("shift", 0),
                "Execuções Inversao": contagens_vmp.get("inversao", 0),
                "Melhor Rota": rota_final_vmp,
            }
        )

        # IMB + BLs
        t0 = time.perf_counter()
        (
            rota_final_imb,
            custo_final_imb,
            rota_init_imb,
            custo_init_imb,
            contagens_imb,
        ) = aplicar_problema_pipe_vnd(
            grafo, 1, insercao_mais_barata, heuristicas_bl, grafo_np
        )
        tempo_total_imb = time.perf_counter() - t0

        resultados_imb[idx] = rota_init_imb
        resultados_imb_busca_local[idx] = rota_final_imb

        metricas_guloso.append(
            {
                "Problema": nome,
                "Heuristica Construtiva": "IMB",
                "Custo Inicial": custo_init_imb,
                "Melhor Custo Final": custo_final_imb,
                "Tempo de Execução (s)": tempo_total_imb,
                "Execuções Swap": contagens_imb.get("swap", 0),
                "Execuções Shift": contagens_imb.get("shift", 0),
                "Execuções Inversao": contagens_imb.get("inversao", 0),
                "Melhor Rota": rota_final_imb,
            }
        )

    df_detalhado = pd.DataFrame(metricas_guloso)

    # Seleciona os melhores resultados de cada instância do pipeline clássico
    idx_melhores = df_detalhado.groupby("Problema")["Melhor Custo Final"].idxmin()
    df_placar = df_detalhado.loc[idx_melhores].copy()
    df_placar["ID"] = df_placar["Problema"].str.extract(r"(\d+)").astype(int)
    df_placar = df_placar.sort_values(by="ID").reset_index(drop=True)
    colunas = ["ID"] + [col for col in df_placar.columns if col != "ID"]
    df_placar = df_placar[colunas]

    if salvar_csv:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        arquivo_timestamp = out_dir / f"resultados_construtivos_BLs_{timestamp}.csv"
        arquivo_latest = out_dir / "resultados_construtivos_BLs_latest.csv"
        arquivo_detalhado_timestamp = (
            out_dir / f"resultados_construtivos_BLs_detalhado_{timestamp}.csv"
        )
        arquivo_detalhado_latest = (
            out_dir / f"resultados_construtivos_BLs_detalhado_latest.csv"
        )
        arquivo_latest = out_dir / "resultados_construtivos_BLs_latest.csv"
        df_placar.to_csv(arquivo_timestamp, index=False)
        df_placar.to_csv(arquivo_latest, index=False)
        df_detalhado.to_csv(arquivo_detalhado_timestamp, index=False)
        df_detalhado.to_csv(arquivo_detalhado_latest, index=False)
        if verbose:
            print(f"Resultados salvos em: {arquivo_timestamp}")

    rotas_dict = {
        "resultados_vmp": resultados_vmp,
        "resultados_vmp_busca_local": resultados_vmp_busca_local,
        "resultados_imb": resultados_imb,
        "resultados_imb_busca_local": resultados_imb_busca_local,
    }

    return df_detalhado, df_placar, rotas_dict


if __name__ == "__main__":
    df_detalhado, df_placar, _ = executar_experimento_hc_bl()
    print("\n--- Placar Heurísticas Construtivas + BLs ---")
    print(
        df_placar[
            [
                "ID",
                "Problema",
                "Heuristica Construtiva",
                "Custo Inicial",
                "Melhor Custo Final",
                "Tempo de Execução (s)",
            ]
        ]
    )
