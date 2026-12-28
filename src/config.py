"""
Global configuration and default parameters for PCV experiments.
"""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_EXCEL_PATH = BASE_DIR / "PCV__Matriz_do_problema.xlsx"

# DEFAULT_RESULTS_DIR = BASE_DIR / "resultados"
DEFAULT_RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Seeds used across experiments
SEEDS = list(range(1000, 1020))
N_SEEDS = len(SEEDS)

# Problem Instance Mapping
MAPPER_TAGS = {
    "problema_1_km": "km_48",
    "problema_2_min": "min_48",
    "problema_3_km": "km_36",
    "problema_4_min": "min_36",
    "problema_5_km": "km_24",
    "problema_6_min": "min_24",
    "problema_7_km": "km_12",
    "problema_8_min": "min_12",
    "problema_9_km": "km_7",
    "problema_10_min": "min_7",
    "problema_11_km": "km_6",
    "problema_12_min": "min_6",
}

# Tag to ID mapping (1 to 12)
TAG_TO_ID = {tag: idx + 1 for idx, tag in enumerate(MAPPER_TAGS.values())}
ID_TO_TAG = {v: k for k, v in TAG_TO_ID.items()}

# Default Metaheuristic Parameters
MAX_AVALIACOES = 1_000_000

# GVNS
GVNS_K_MAX = 6
GVNS_ALPHA = 0.0094

# GRASP
GRASP_ALPHA_CLASSIC = 0.951
GRASP_ALPHA_MEAN = 0.15

# GRASP + GVNS
GRASP_GVNS_ALPHA = 0.6056
GRASP_GVNS_K_MAX = 2
GRASP_GVNS_MAX_ITER_SEM_MELHORIA = 20
GRASP_GVNS_N_REINICIOS = 10

# Genetic Algorithm (GA)
GA_POP_SIZE = 70
GA_NUM_GERACOES = 100
GA_TAXA_MUTACAO = 0.3589
GA_NUM_EXECUCOES = 20
GA_PROP_GREEDY = 0.7436

# Memetic Algorithm (AM)
MEMETIC_POP_SIZE = 33
MEMETIC_NUM_GERACOES = 20
MEMETIC_TAXA_MUTACAO = 0.0937
MEMETIC_PROB_BUSCA_LOCAL = 0.2751
MEMETIC_PROP_GREEDY = 0.9281
