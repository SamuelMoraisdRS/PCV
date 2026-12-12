"""
Module for loading distance/time matrices and setting up PCV instances.
"""

from typing import Dict, List, Tuple
from pathlib import Path
import pandas as pd

from src.config import DEFAULT_EXCEL_PATH, MAPPER_TAGS


def load_raw_data(excel_path: str | Path | None = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Loads raw matrices and city metadata from the Excel workbook.
    """
    path = Path(excel_path or DEFAULT_EXCEL_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Excel file not found at: {path}")

    matriz_km = pd.read_excel(path, sheet_name="Km")
    matriz_min = pd.read_excel(path, sheet_name="Min")
    cidades = pd.read_excel(path, sheet_name="Cidades")

    return matriz_km, matriz_min, cidades


def get_submatrices(
    matriz_km: pd.DataFrame,
    matriz_min: pd.DataFrame
) -> Dict[str, pd.DataFrame]:
    """
    Generates all submatrices for the 12 problem instances as configured in the notebook.
    """
    submatrices: Dict[str, pd.DataFrame] = {
        'km_48': matriz_km[list(range(1,49))].iloc[0:48].copy(),
        'min_48': matriz_min[list(range(1,49))].iloc[0:48].copy(),
        'km_36': matriz_km[list(range(1, 37))].iloc[0:36].copy(),
        'min_36': matriz_min[list(range(1, 37))].iloc[0:36].copy(),
        'km_24': matriz_km[list(range(1, 25))].iloc[0:24].copy(),
        'min_24': matriz_min[list(range(1, 25))].iloc[0:24].copy(),
        'km_12': matriz_km[list(range(1, 13))].iloc[0:12].copy(),
        'min_12': matriz_min[list(range(1, 13))].iloc[0:12].copy(),
    }

    for key, df in submatrices.items():
        df.fillna(0.0, inplace=True)   # ou: np.fill_diagonal(df.values, 0)

    # 7 Cidades
    cidades_7 = [1, 7, 8, 9, 10, 11, 12]
    indices_7 = [c - 1 for c in cidades_7]

    matriz_km_7 = matriz_km[cidades_7].iloc[indices_7].copy()
    matriz_km_7.index = range(len(cidades_7))
    matriz_km_7.columns = range(1, len(cidades_7) + 1)
    submatrices['km_7'] = matriz_km_7

    matriz_min_7 = matriz_min[cidades_7].iloc[indices_7].copy()
    matriz_min_7.index = range(len(cidades_7))
    matriz_min_7.columns = range(1, len(cidades_7) + 1)
    submatrices['min_7'] = matriz_min_7

    # 6 Cidades
    submatrices['km_6'] = matriz_km[list(range(1, 7))].iloc[0:6].copy()
    submatrices['min_6'] = matriz_min[list(range(1, 7))].iloc[0:6].copy()

    return submatrices


def get_problem_instances(
    excel_path: str | Path | None = None
) -> Tuple[List[Tuple[str, pd.DataFrame, int]], List[Tuple[str, pd.DataFrame, int]], Dict[int, pd.DataFrame]]:
    """
    Loads data and returns:
    1. instancias_problema: list of ('km_48', df, 0), ...
    2. problemas_mapeados: list of ('problema_1_km', df, 0), ...
    3. mapeamento_problemas: dict of {1: df_km_48, ..., 12: df_min_6}
    """
    matriz_km, matriz_min, _ = load_raw_data(excel_path)
    subm = get_submatrices(matriz_km, matriz_min)

    instancias_problema = [
        ('km_48', subm['km_48'], 0),
        ('min_48', subm['min_48'], 1),
        ('km_36', subm['km_36'], 2),
        ('min_36', subm['min_36'], 3),
        ('km_24', subm['km_24'], 4),
        ('min_24', subm['min_24'], 5),
        ('km_12', subm['km_12'], 6),
        ('min_12', subm['min_12'], 7),
        ('km_7', subm['km_7'], 8),
        ('min_7', subm['min_7'], 9),
        ('km_6', subm['km_6'], 10),
        ('min_6', subm['min_6'], 11),
    ]

    problemas_mapeados = [
        (f'problema_{idx+1}_{tag.split("_")[0]}', subm[tag], idx)
        for idx, tag in enumerate(MAPPER_TAGS.values())
    ]

    mapeamento_problemas = {
        idx + 1: subm[tag]
        for idx, tag in enumerate(MAPPER_TAGS.values())
    }

    return instancias_problema, problemas_mapeados, mapeamento_problemas
