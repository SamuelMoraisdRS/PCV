"""
Experimento: Heurísticas Construtivas (VMP e IMB) com Buscas Locais Individuais (Swap, Shift e Inversão).
Cada busca local (primeira melhoria) é aplicada isoladamente sobre a solução inicial de cada HC.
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
from src.cost import preparar_matriz_custo
from src.data_loader import get_problem_instances
from src.constructive import vizinho_mais_proximo, insercao_mais_barata
from src.local_search import swap, shift, inversao, busca_local_primeira_melhoria


def executar_experimento_hc_bl(
    excel_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    salvar_csv: bool = True,
    verbose: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, List]]:
    """
    Executa cada heurística construtiva (VMP e IMB) seguida isoladamente por
    cada busca local de primeira melhoria (swap, shift, inversão) para todas as instâncias.

    Retorna:
    - df_detalhado: métricas completas para todas as combinações HC + BL
    - df_placar: tabela com a melhor combinação (HC + BL) por problema
    - rotas_dict: rotas iniciais e melhores rotas pós-busca local
    """
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, problemas_mapeados, _ = get_problem_instances(excel_path)

    n_instancias = len(problemas_mapeados)
    resultados_vmp = [None] * n_instancias
    resultados_vmp_busca_local = [None] * n_instancias
    resultados_imb = [None] * n_instancias
    resultados_imb_busca_local = [None] * n_instancias

    metricas_detalhadas = []
    heuristicas_construtivas = [
        ("VMP", vizinho_mais_proximo),
        ("IMB", insercao_mais_barata),
    ]
    heuristicas_bl = [swap, shift, inversao]

    if verbose:
        print(
            f"Iniciando Heurísticas Construtivas + Buscas Locais Individuais ({n_instancias} instâncias)..."
        )

    for nome, grafo, idx in problemas_mapeados:
        grafo_d = preparar_matriz_custo(grafo.to_numpy())

        for hc_nome, hc_fn in heuristicas_construtivas:
            melhor_custo_hc = float("inf")
            melhor_rota_hc = None

            for heuristica_bl in heuristicas_bl:
                t0 = time.perf_counter()
                rota_init, custo_init = hc_fn(grafo, 1)
                rota_final, custo_final = busca_local_primeira_melhoria(
                    list(rota_init), custo_init, heuristica_bl, grafo_d
                )
                tempo_total = time.perf_counter() - t0

                if hc_nome == "VMP" and resultados_vmp[idx] is None:
                    resultados_vmp[idx] = list(rota_init)
                elif hc_nome == "IMB" and resultados_imb[idx] is None:
                    resultados_imb[idx] = list(rota_init)

                if custo_final < melhor_custo_hc:
                    melhor_custo_hc = custo_final
                    melhor_rota_hc = rota_final

                metricas_detalhadas.append(
                    {
                        "Problema": nome,
                        "Heuristica Construtiva": hc_nome,
                        "Busca Local": heuristica_bl.__name__,
                        "Custo Inicial": custo_init,
                        "Melhor Custo Final": custo_final,
                        "Tempo de Execução (s)": tempo_total,
                        "Melhor Rota": rota_final,
                    }
                )

            if hc_nome == "VMP":
                resultados_vmp_busca_local[idx] = melhor_rota_hc
            else:
                resultados_imb_busca_local[idx] = melhor_rota_hc

    df_detalhado = pd.DataFrame(metricas_detalhadas)

    # Seleciona o melhor par (HC + BL individual) por instância
    idx_melhores = df_detalhado.groupby("Problema")["Melhor Custo Final"].idxmin()
    df_placar = df_detalhado.loc[idx_melhores].copy()
    df_placar["ID"] = df_placar["Problema"].str.extract(r"(\d+)").astype(int)
    df_placar = df_placar.sort_values(by="ID").reset_index(drop=True)
    colunas = ["ID"] + [col for col in df_placar.columns if col != "ID"]
    df_placar = df_placar[colunas]

    if salvar_csv:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        arquivo_timestamp = (
            out_dir / f"resultados_hc_buscas_locais_{timestamp}.csv"
        )
        arquivo_latest = out_dir / "resultados_hc_buscas_locais_latest.csv"
        arquivo_detalhado_timestamp = (
            out_dir / f"resultados_hc_buscas_locais_detalhado_{timestamp}.csv"
        )
        arquivo_detalhado_latest = (
            out_dir / "resultados_hc_buscas_locais_detalhado_latest.csv"
        )
        df_placar.to_csv(arquivo_timestamp, index=False)
        df_placar.to_csv(arquivo_latest, index=False)
        df_detalhado.to_csv(arquivo_detalhado_timestamp, index=False)
        df_detalhado.to_csv(arquivo_detalhado_latest, index=False)
        if verbose:
            print(f"Resultados salvos em: ")
            print(f"- {arquivo_timestamp}")
            print(f"- {arquivo_detalhado_timestamp}")

    rotas_dict = {
        "resultados_vmp": resultados_vmp,
        "resultados_vmp_busca_local": resultados_vmp_busca_local,
        "resultados_imb": resultados_imb,
        "resultados_imb_busca_local": resultados_imb_busca_local,
    }

    return df_detalhado, df_placar, rotas_dict


if __name__ == "__main__":
    df_detalhado, df_placar, _ = executar_experimento_hc_bl()
    print("\n--- Placar Heurísticas Construtivas + Buscas Locais Individuais ---")
    print(
        df_placar[
            [
                "ID",
                "Problema",
                "Heuristica Construtiva",
                "Busca Local",
                "Custo Inicial",
                "Melhor Custo Final",
                "Tempo de Execução (s)",
            ]
        ]
    )
