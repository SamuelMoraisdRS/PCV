"""
Experiments package containing reproducible experiment scripts matching the PCV notebook.
"""

from src.experiments.exp_hc_bl import executar_experimento_hc_bl
from src.experiments.exp_hc_pipe_vnd import executar_experimento_hc_pipe_vnd
from src.experiments.exp_hc_basic_vnd import (
    executar_experimento_hc_basic_vnd,
    executar_experimento_hc_vnd,
)
from src.experiments.exp_gvns import executar_experimento_gvns
from src.experiments.exp_ga_memetico import executar_experimento_ga_memetico
from src.experiments.exp_consolidado import (
    consolidar_resultados,
    gerar_consolidado_compacto,
)

__all__ = [
    "executar_experimento_hc_bl",
    "executar_experimento_hc_pipe_vnd",
    "executar_experimento_hc_basic_vnd",
    "executar_experimento_hc_vnd",
    "executar_experimento_gvns",
    "executar_experimento_ga_memetico",
    "consolidar_resultados",
    "gerar_consolidado_compacto",
]
