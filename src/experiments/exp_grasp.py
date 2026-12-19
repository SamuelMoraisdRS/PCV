"""
Experimento: GRASP (Greedy Randomized Adaptive Search Procedure).
Executa as três variantes de LRC (alpha, mean, mean_alpha) por instância.

Estrutura baseada em exp_gvns.py.
"""

from typing import Dict, List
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

from src.config import DEFAULT_RESULTS_DIR, MAX_AVALIACOES, SEEDS
from src.data_loader import get_problem_instances
from src.local_search import swap, shift, inversao, busca_local_pipe_vnd
from src.metaheuristics.grasp import grasp_alpha, grasp_mean, grasp_mean_alpha

# Defaults (recomendado mover para src/config.py)
try:
    from src.config import (
        GRASP_ALPHA_CLASSIC,
        GRASP_ALPHA_MEAN,
    )
except ImportError:
    GRASP_ALPHA_CLASSIC = 0.15
    GRASP_ALPHA_MEAN = 0.3

# Dispatch: variante → (função, precisa de alpha?)
_VARIANTES_DISPATCH = {
    "alpha":      (grasp_alpha,      True),
    "mean":       (grasp_mean,       False),
    "mean_alpha": (grasp_mean_alpha, True),
}


def _obter_nomes_instancias(instancias_problema) -> Dict[int, str]:
    """Extrai {id_1based: nome} de instancias_problema (lista de tuplas)."""
    nomes: Dict[int, str] = {}
    for idx, item in enumerate(instancias_problema or []):
        if isinstance(item, (tuple, list)) and len(item) >= 1:
            nome = item[0]
            idx_0based = item[2] if len(item) >= 3 and isinstance(item[2], int) else idx
            nomes[idx_0based + 1] = nome
    return nomes


def executar_experimento_grasp(
    variantes: Dict[str, float | None] | None = None,
    seeds: List[int] | None = None,
    alvos_ids: List[int] | None = None,
    max_iter_sem_melhoria: int | None = None,
    n_avaliacoes: int = MAX_AVALIACOES,
    usar_busca_local: bool = True,
    excel_path: str | Path | None = None,
    output_dir: str | Path | None = None,
    salvar_csv: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Aplica as três variantes do GRASP a cada instância e retorna estatísticas
    em formato long (uma linha por instância × variante).

    Parâmetros:
    - variantes: dict variante→alpha. Se None, usa:
        {"alpha": 0.15, "mean": None, "mean_alpha": 0.3}
    - seeds: lista de seeds. Se None, usa SEEDS do config (1000-1019).
      IMPORTANTE: use o MESMO conjunto para todas as variantes (pareamento).
    - alvos_ids: IDs (1 a 12) a executar. Se None, executa todos.
    - max_iter_sem_melhoria: limite de iterações consecutivas sem melhoria (None = sem limite).
    - n_avaliacoes: orçamento máximo de avaliações da função objetivo.
    - usar_busca_local: se True, aplica Pipe-VND após cada construção.
    """
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    if seeds is None:
        seeds = list(SEEDS)
    if variantes is None:
        variantes = {
            "alpha": GRASP_ALPHA_CLASSIC,
            "mean": None,
            "mean_alpha": GRASP_ALPHA_MEAN,
        }

    # Validação
    for var in variantes:
        if var not in _VARIANTES_DISPATCH:
            raise ValueError(
                f"Variante desconhecida: {var!r}. Use {list(_VARIANTES_DISPATCH)}"
            )
    for var, alpha in variantes.items():
        _, precisa_alpha = _VARIANTES_DISPATCH[var]
        if precisa_alpha and alpha is None:
            raise ValueError(f"Variante {var!r} requer alpha")

    # Obter instâncias e nomes
    instancias_problema, _, mapeamento_problemas = get_problem_instances(excel_path)
    for nome, matriz, _ in instancias_problema:
        arr = matriz.to_numpy()
        print(f"{nome}: shape={arr.shape}, dtype={arr.dtype}, "
              f"NaN={np.isnan(arr).sum() if arr.dtype != object else 'object'}, "
              f"inf={np.isinf(arr).sum() if arr.dtype != object else 'object'}")
        print(f"  [0,0]={arr[0,0]!r}, [0,1]={arr[0,1]!r}, [1,1]={arr[1,1]!r}")
    nome_por_id = _obter_nomes_instancias(instancias_problema)

    heuristicas_bl = [swap, shift, inversao] if usar_busca_local else None

    # Estrutura: {id: {variante: {custos, tempos, melhor_custo, melhor_rota}}}
    resultados: Dict[int, Dict[str, Dict]] = {}

    for id_problema in sorted(mapeamento_problemas.keys()):
        if alvos_ids is not None and id_problema not in alvos_ids:
            continue

        grafo = mapeamento_problemas[id_problema]
        nome_instancia = nome_por_id.get(id_problema, f"problema_{id_problema}")
        resultados[id_problema] = {}

        for variante, alpha in variantes.items():
            funcao, precisa_alpha = _VARIANTES_DISPATCH[variante]

            if verbose:
                alpha_str = f" (alpha={alpha})" if precisa_alpha else ""
                print(
                    f"\nGRASP[{variante}]{alpha_str} — "
                    f"ID {id_problema} ({nome_instancia}) "
                    f"com {len(seeds)} seeds..."
                )

            custos: List[float] = []
            tempos: List[float] = []
            melhor_custo = float("inf")
            melhor_rota = None

            for seed in seeds:
                # Mesma seed para todas as variantes → pareamento
                random.seed(seed)
                np.random.seed(seed)

                kwargs = dict(
                    max_iter_sem_melhoria=max_iter_sem_melhoria,
                    n_avaliacoes=n_avaliacoes,
                    vertice_inicial=1,
                    heuristicas_busca_local=heuristicas_bl,
                )
                if precisa_alpha:
                    kwargs["alpha"] = alpha

                t0 = time.perf_counter()
                rota, custo = funcao(grafo, **kwargs)
                tempo = time.perf_counter() - t0

                custos.append(float(custo))
                tempos.append(tempo)

                if custo < melhor_custo:
                    melhor_custo = float(custo)
                    melhor_rota = rota

                if verbose:
                    print(
                        f"  Seed {seed} concluída em {tempo:.3f}s | "
                        f"Custo: {custo:.2f}"
                    )

            resultados[id_problema][variante] = {
                "custos": np.array(custos),
                "tempos": np.array(tempos),
                "melhor_custo": melhor_custo,
                "melhor_rota": melhor_rota,
            }

    # === Pós-processamento: estatísticas locais e globais ===
    linhas: List[Dict] = []

    for id_problema in sorted(resultados.keys()):
        nome_instancia = nome_por_id.get(id_problema, f"problema_{id_problema}")

        # Melhor global entre variantes (para freq_global)
        melhor_global = min(
            r["melhor_custo"] for r in resultados[id_problema].values()
        )

        for variante, dados in resultados[id_problema].items():
            custos = dados["custos"]
            tempos = dados["tempos"]
            alpha = variantes[variante]

            melhor_local = dados["melhor_custo"]
            freq_local = int(np.sum(np.isclose(custos, melhor_local)))
            freq_global = int(np.sum(np.isclose(custos, melhor_global)))
            desvio = float(custos.std(ddof=1)) if len(custos) > 1 else 0.0

            linhas.append({
                "ID": id_problema,
                "Instância": nome_instancia,
                "Variante": variante,
                "Alpha": alpha if alpha is not None else float("nan"),
                "Custo Médio": float(custos.mean()),
                "Desvio Padrão": desvio,
                "Melhor Custo": float(melhor_local),
                "Mediana": float(np.median(custos)),
                "Min": float(custos.min()),
                "Max": float(custos.max()),
                "Freq. Melhor Local": freq_local,
                "Freq. Melhor Global": freq_global,
                "Tempo Médio (s)": float(tempos.mean()),
                "Tempo Total (s)": float(tempos.sum()),
                "Melhor Rota": dados["melhor_rota"],
            })

    df = pd.DataFrame(linhas)

    if salvar_csv:
        csv_path = out_dir / "resultados_experimentais_grasp.csv"
        df.to_csv(csv_path, index=False)
        if verbose:
            print(f"\nResultados GRASP salvos em: {csv_path}")

    return df


# ==============================================================================
# Relatório formatado (opcional, para inspeção visual)
# ==============================================================================


def formatar_relatorio_grasp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Versão formatada do DataFrame para exibição (não usar em análises).

    Mantém o mesmo estilo dos relatórios do GVNS, com strings
    'média ± desvio' no lugar de valores numéricos.
    """
    df_fmt = df.copy()
    df_fmt["Custo Médio"] = df_fmt.apply(
        lambda r: f"{r['Custo Médio']:.2f} ± {r['Desvio Padrão']:.2f}",
        axis=1,
    )
    df_fmt["Alpha"] = df_fmt["Alpha"].apply(
        lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    )
    df_fmt["Tempo Médio (s)"] = df_fmt["Tempo Médio (s)"].apply(lambda x: f"{x:.3f}s")
    df_fmt["Melhor Custo"] = df_fmt["Melhor Custo"].apply(lambda x: f"{x:.2f}")
    df_fmt["Freq. Melhor Global"] = df_fmt["Freq. Melhor Global"].apply(lambda x: f"{x}x")
    return df_fmt.drop(columns=["Desvio Padrão", "Mediana", "Min", "Max", "Tempo Total (s)"])


# ==============================================================================
# CLI
# ==============================================================================


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executa o experimento GRASP.")
    parser.add_argument(
        "--variantes", nargs="+",
        choices=list(_VARIANTES_DISPATCH.keys()),
        default=None,
        help="Variantes a executar (padrão: todas)."
    )
    parser.add_argument(
        "--alphas", nargs="+", type=float, default=None,
        help="Alphas para as variantes que precisam (na ordem das variantes)."
    )
    parser.add_argument(
        "--instances", type=int, nargs="+", default=None,
        help="IDs das instâncias alvo (ex: 11 12)."
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Lista de seeds personalizadas."
    )
    parser.add_argument(
        "--iteracoes-sem-melhoria", type=int, default=None,
        help="Iterações consecutivas sem melhoria no GRASP (padrão: None = sem limite)."
    )
    parser.add_argument(
        "--avaliacoes", type=int, default=MAX_AVALIACOES,
        help=f"Orçamento máximo de avaliações (padrão: {MAX_AVALIACOES})."
    )
    parser.add_argument(
        "--sem-busca-local", action="store_true",
        help="Desativa a busca local (GRASP construtivo puro)."
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Execução rápida (instâncias 11 e 12 com 2 seeds)."
    )
    args = parser.parse_args()

    # Configurar variantes
    if args.variantes is None:
        variantes = {
            "alpha": GRASP_ALPHA_CLASSIC,
            "mean": None,
            "mean_alpha": GRASP_ALPHA_MEAN,
        }
    else:
        alpha_defaults = {
            "alpha": GRASP_ALPHA_CLASSIC,
            "mean": None,
            "mean_alpha": GRASP_ALPHA_MEAN,
        }
        variantes = {}
        for i, var in enumerate(args.variantes):
            if var == "mean":
                variantes[var] = None
            elif args.alphas and i < len(args.alphas):
                variantes[var] = args.alphas[i]
            else:
                variantes[var] = alpha_defaults[var]

    alvos = [11, 12] if args.quick else args.instances
    s = [1000, 1001] if args.quick else args.seeds

    df_res = executar_experimento_grasp(
        variantes=variantes,
        seeds=s,
        alvos_ids=alvos,
        max_iter_sem_melhoria=args.iteracoes_sem_melhoria,
        n_avaliacoes=args.avaliacoes,
        usar_busca_local=not args.sem_busca_local,
    )

    print("\n--- Resultados Experimentais GRASP ---")
    df_fmt = formatar_relatorio_grasp(df_res)
    print(df_fmt.to_string(index=False))
