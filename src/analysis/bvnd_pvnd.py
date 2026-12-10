from typing import Dict, List, Tuple
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_RESULTS_DIR, SEEDS


results_dir = Path(DEFAULT_RESULTS_DIR)

df_bvnd_detalhado = pd.read_csv(results_dir / 'resultados_hc_bvnd_detalhado_latest.csv')
df_pvnd_detalhado = pd.read_csv(results_dir / 'resultados_hc_pipe_vnd_detalhado_latest.csv')

df_bvnd_resumo = pd.read_csv(results_dir / 'resultados_hc_bvnd_latest.csv')
df_pvnd_resumo = pd.read_csv(results_dir / 'resultados_hc_pipe_vnd_latest.csv')

print("--- Resumo BVND ---")
print(df_bvnd_resumo.head())

print("\n--- Resumo PVND ---")
print(df_pvnd_resumo.head())

# == Agregar resdf_agg = pd.merge(
df_agg = pd.merge(
    df_bvnd_detalhado,
    df_pvnd_detalhado,
    on=['Problema', 'Heuristica Construtiva'],
    suffixes=('_BVND', '_PVND')
)

df_agg['Melhoria_Custo_Abs'] = df_agg['Melhor Custo Final_BVND'] - df_agg['Melhor Custo Final_PVND']
df_agg['Melhoria_Custo_Pct'] = ((df_agg['Melhor Custo Final_BVND'] - df_agg['Melhor Custo Final_PVND']) / df_agg['Melhor Custo Final_BVND']) * 100
df_agg['Reducao_Tempo_Pct'] = ((df_agg['Tempo de Execução (s)_BVND'] - df_agg['Tempo de Execução (s)_PVND']) / df_agg['Tempo de Execução (s)_BVND']) * 100
df_agg['Speedup'] = df_agg['Tempo de Execução (s)_BVND'] / df_agg['Tempo de Execução (s)_PVND']


# Criar diretório de análise, caso não exista
analise_dir = results_dir / "analise"
analise_dir.mkdir(parents=True, exist_ok=True)

# Salvar dataframe agregado como CSV
df_agg.to_csv(
    analise_dir / "resultados_agregados.csv",
    index=False,
    encoding="utf-8"
)

print(f"\nResultados agregados salvos em: {analise_dir / 'resultados_agregados.csv'}")
