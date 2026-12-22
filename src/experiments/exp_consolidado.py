"""
Experimento / Módulo de Consolidação:
Unifica os resultados de HC+BL, HC+VND, GVNS, GRASP+GVNS, GA e Memético+VND gerando a tabela consolidada
final em CSV e Excel (Células 85-86 do PCV.ipynb).
"""

from pathlib import Path
import sys
import pandas as pd

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_RESULTS_DIR, MAPPER_TAGS


def consolidar_resultados(
    df_placar_bl: pd.DataFrame | None = None,
    df_placar_vnd: pd.DataFrame | None = None,
    df_gvns: pd.DataFrame | None = None,
    df_ga_memetico: pd.DataFrame | None = None,
    df_grasp_gvns: pd.DataFrame | None = None,
    output_dir: str | Path | None = None,
    salvar: bool = True,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Consolida as tabelas de métricas dos métodos em um único DataFrame padronizado.
    Se algum DataFrame não for fornecido diretamente, tenta carregar o CSV mais recente de output_dir.
    """
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)

    # 1. Carregar HC + BL
    if df_placar_bl is None:
        bl_csv = out_dir / "resultados_construtivos_BLs_latest.csv"
        if not bl_csv.exists():
            # Procura por qualquer resultados_construtivos_BLs_*.csv
            bl_files = sorted(out_dir.glob("resultados_construtivos_BLs_*.csv"))
            bl_csv = bl_files[-1] if bl_files else None
        if bl_csv and bl_csv.exists():
            df_placar_bl = pd.read_csv(bl_csv)
        else:
            raise FileNotFoundError(f"Resultados de HC+BL não encontrados em {out_dir}")

    # 2. Carregar HC + VND
    if df_placar_vnd is None:
        vnd_csv = out_dir / "resultados_construtivas_vnd_latest.csv"
        if not vnd_csv.exists():
            vnd_files = sorted(out_dir.glob("resultados_construtivas_vnd_*.csv"))
            vnd_csv = vnd_files[-1] if vnd_files else None
        if vnd_csv and vnd_csv.exists():
            df_placar_vnd = pd.read_csv(vnd_csv)
        else:
            raise FileNotFoundError(f"Resultados de HC+VND não encontrados em {out_dir}")

    # 3. Carregar GVNS
    if df_gvns is None:
        gvns_csv = out_dir / "resultados_experimentais_gvns.csv"
        if gvns_csv.exists():
            df_gvns = pd.read_csv(gvns_csv)
        else:
            raise FileNotFoundError(f"Resultados de GVNS não encontrados em {out_dir}")

    # 4. Carregar GA vs Memético+VND
    if df_ga_memetico is None:
        ga_mem_csv = out_dir / "resultados_comparativo_ga_memetico.csv"
        if ga_mem_csv.exists():
            df_ga_memetico = pd.read_csv(ga_mem_csv)
        else:
            # Fallback se existir consolidados anterior com as colunas do GA
            old_cons = out_dir / "resultados_consolidados.csv"
            if old_cons.exists():
                df_ga_memetico = pd.read_csv(old_cons)
            else:
                raise FileNotFoundError(f"Resultados de GA/Memético+VND não encontrados em {out_dir}")

    # 5. Carregar GRASP+GVNS
    if df_grasp_gvns is None:
        grasp_gvns_csv = out_dir / "resultados_experimentais_grasp_gvns.csv"
        if grasp_gvns_csv.exists():
            df_grasp_gvns = pd.read_csv(grasp_gvns_csv)
        else:
            raise FileNotFoundError(f"Resultados de GRASP+GVNS não encontrados em {out_dir}")

    # Processamento HC + BL
    df_bl_temp = df_placar_bl.copy()
    df_bl_temp['Instância'] = df_bl_temp['Problema'].map(MAPPER_TAGS)
    df_bl_resumo = df_bl_temp.rename(columns={
        'Melhor Custo Final': 'HC+BL Melhor',
        'Tempo de Execução (s)': 'HC+BL Tempo (s)'
    })[['Instância', 'HC+BL Melhor', 'HC+BL Tempo (s)']]

    # Processamento HC + VND
    df_vnd_temp = df_placar_vnd.copy()
    df_vnd_temp['Instância'] = df_vnd_temp['Problema'].map(MAPPER_TAGS)
    df_vnd_resumo = df_vnd_temp.rename(columns={
        'Melhor Custo Final': 'HC+VND Melhor',
        'Tempo de Execução (s)': 'HC+VND Tempo (s)'
    })[['Instância', 'HC+VND Melhor', 'HC+VND Tempo (s)']]

    # Processamento GVNS
    df_gvns_temp = df_gvns.copy()
    df_gvns_temp = df_gvns_temp.rename(columns={
        'Instância': 'Nome_Instancia',
        'GVNS Melhor Custo': 'GVNS Melhor',
    })
    # Mapeia se a coluna contiver 'problema_X_...'
    if 'Nome_Instancia' in df_gvns_temp.columns and df_gvns_temp['Nome_Instancia'].iloc[0] in MAPPER_TAGS:
        df_gvns_temp['Instância'] = df_gvns_temp['Nome_Instancia'].map(MAPPER_TAGS)
    elif 'Instância' not in df_gvns_temp.columns:
        df_gvns_temp['Instância'] = df_gvns_temp.get('Nome_Instancia', list(MAPPER_TAGS.values())[:len(df_gvns_temp)])
    df_gvns_resumo = df_gvns_temp[['Instância', 'GVNS Custo Médio', 'GVNS Melhor', 'GVNS Tempo Médio (s)']]

    # Processamento GRASP+GVNS
    df_grasp_gvns_temp = df_grasp_gvns.copy()
    col_inst_gg = 'Instância' if 'Instância' in df_grasp_gvns_temp.columns else 'Nome_Instancia'
    df_grasp_gvns_temp['Instância'] = df_grasp_gvns_temp[col_inst_gg].map(
        lambda x: MAPPER_TAGS.get(str(x), str(x))
    )
    df_grasp_gvns_temp = df_grasp_gvns_temp.rename(columns={
        'GRASP+GVNS Melhor Custo': 'GRASP+GVNS Melhor',
    })
    df_grasp_gvns_resumo = df_grasp_gvns_temp[[
        'Instância', 'GRASP+GVNS Custo Médio', 'GRASP+GVNS Melhor', 'GRASP+GVNS Tempo Médio (s)'
    ]]

    # Base: GA vs Memético+VND (normaliza colunas legadas se necessário)
    df_ga_mem_norm = df_ga_memetico.copy()
    rename_mem = {
        'Memético Melhor': 'Memético+VND Melhor',
        'Memético Custo Médio': 'Memético+VND Custo Médio',
        'Memético Tempo Médio (s)': 'Memético+VND Tempo Médio (s)',
        'Memético Freq. Melhor': 'Memético+VND Freq. Melhor',
    }
    df_ga_mem_norm = df_ga_mem_norm.rename(columns={
        k: v for k, v in rename_mem.items()
        if k in df_ga_mem_norm.columns and v not in df_ga_mem_norm.columns
    })
    df_base = df_ga_mem_norm[[
        'Instância', 'GA Melhor', 'Memético+VND Melhor',
        'GA Custo Médio', 'Memético+VND Custo Médio',
        'GA Tempo Médio (s)', 'Memético+VND Tempo Médio (s)'
    ]].copy()

    # Merges
    df_consolidado = pd.merge(df_base, df_bl_resumo, on='Instância', how='left')
    df_consolidado = pd.merge(df_consolidado, df_vnd_resumo, on='Instância', how='left')
    df_consolidado = pd.merge(df_consolidado, df_gvns_resumo, on='Instância', how='left')
    df_consolidado = pd.merge(df_consolidado, df_grasp_gvns_resumo, on='Instância', how='left')

    colunas_ordenadas = [
        'Instância',
        'HC+BL Melhor', 'HC+VND Melhor', 'GA Melhor', 'Memético+VND Melhor', 'GVNS Melhor', 'GRASP+GVNS Melhor',
        'GA Custo Médio', 'Memético+VND Custo Médio', 'GVNS Custo Médio', 'GRASP+GVNS Custo Médio',
        'HC+BL Tempo (s)', 'HC+VND Tempo (s)', 'GA Tempo Médio (s)', 'Memético+VND Tempo Médio (s)', 'GVNS Tempo Médio (s)', 'GRASP+GVNS Tempo Médio (s)'
    ]

    # Formatar tempos de HC+BL e HC+VND
    df_consolidado['HC+BL Tempo (s)'] = df_consolidado['HC+BL Tempo (s)'].apply(
        lambda x: f"{x:.3f}s" if isinstance(x, (int, float)) else str(x)
    )
    df_consolidado['HC+VND Tempo (s)'] = df_consolidado['HC+VND Tempo (s)'].apply(
        lambda x: f"{x:.3f}s" if isinstance(x, (int, float)) else str(x)
    )

    df_consolidado = df_consolidado[colunas_ordenadas]

    if salvar:
        csv_file = out_dir / "resultados_consolidados.csv"
        excel_file = out_dir / "resultados_consolidados.xlsx"
        df_consolidado.to_csv(csv_file, index=False)
        df_consolidado.to_excel(excel_file, index=False)
        if verbose:
            print(f"Resultados consolidados salvos em:")
            print(f" - CSV:   {csv_file}")
            print(f" - Excel: {excel_file}")

    return df_consolidado


if __name__ == "__main__":
    df_res = consolidar_resultados()
    print("\n--- Tabela Consolidada Geral ---")
    print(df_res.to_string(index=False))
