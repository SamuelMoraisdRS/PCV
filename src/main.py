"""
Master CLI Entrypoint for PCV (Traveling Salesperson Problem) Experiments.
Executes individual or all methods and experimentations.
"""

from pathlib import Path
import argparse
import math
import sys

import pandas as pd

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_RESULTS_DIR, DEFAULT_EXCEL_PATH, MAPPER_TAGS, SEEDS
from src.data_loader import get_problem_instances
from src.experiments.exp_hc_bl import executar_experimento_hc_bl
from src.experiments.exp_hc_pipe_vnd import executar_experimento_hc_pipe_vnd
from src.experiments.exp_hc_basic_vnd import executar_experimento_hc_basic_vnd
from src.experiments.exp_gvns import executar_experimento_gvns
from src.experiments.exp_ga_memetico import executar_experimento_ga_memetico
from src.experiments.exp_grasp import GRASP_ALPHA_MEAN, executar_experimento_grasp
from src.experiments.exp_grasp_gvns import executar_experimento_grasp_gvns
from src.experiments.exp_consolidado import consolidar_resultados


def main():
    parser = argparse.ArgumentParser(
        description="Execução dos experimentos de PCV (Heurísticas Construtivas, Buscas Locais, VND, GVNS, GRASP+GVNS, GA e Memético+VND)."
    )
    parser.add_argument(
        "--exp",
        type=str,
        choices=[
            "all",
            "hc_bl",
            # "hc_buscas_locais",
            "hc_pipe_vnd",
            "hc_basic_vnd",
            "hc_vnd",
            "gvns",
            "ga_memetico",
            "grasp",
            "grasp_mean",
            "grasp_m_a",
            "grasp_gvns",
            "consolidado",
        ],
        default="consolidado",
        help="Experimento a ser executado (padrão: consolidado)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Modo de verificação rápida (executa instâncias menores com 2 seeds)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Lista de seeds para metaheurísticas (padrão: 20 seeds de 1000 a 1019)",
    )
    parser.add_argument(
        "--instances",
        type=int,
        nargs="+",
        default=None,
        help="IDs numéricos das instâncias (1 a 12)",
    )
    parser.add_argument(
        "--excel",
        type=str,
        default=str(DEFAULT_EXCEL_PATH),
        help=f"Caminho para o arquivo Excel do problema (padrão: {DEFAULT_EXCEL_PATH})",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
        help=f"Diretório para salvar resultados (padrão: {DEFAULT_RESULTS_DIR})",
    )

    args = parser.parse_args()

    out_dir = Path(args.output)
    excel_path = Path(args.excel)

    seeds = [1000, 1001] if args.quick else (args.seeds or list(SEEDS))

    if args.exp != "consolidado":
        instancias_todas, _, _ = get_problem_instances(excel_path)
        if args.quick:
            alvos_ids = [11, 12]
            alvos_inst = [
                inst for inst in instancias_todas if inst[0] in ["km_6", "min_6"]
            ]
        elif args.instances:
            alvos_ids = args.instances
            alvos_inst = [
                inst for inst in instancias_todas if (inst[2] + 1) in alvos_ids
            ]
        else:
            alvos_ids = None
            alvos_inst = instancias_todas
    else:
        alvos_ids = args.instances
        alvos_inst = None

    print(f"=== PCV Experiment Framework ===")
    print(f"Experimento: {args.exp} | Quick Mode: {args.quick} | Seeds: {len(seeds)}")
    print(f"Excel: {excel_path} | Resultados: {out_dir}\n")

    rotas_dict = None
    df_placar_bl = None
    df_placar_vnd = None
    df_gvns = None
    df_ga_memetico = None
    df_grasp = None
    df_grasp_gvns = None

    if args.exp in ["all", "hc_bl"]:
        print(
            "\n>>> [1/6] Executando Heurísticas Construtivas + Buscas Locais (Individuais)..."
        )
        _, df_placar_bl, rotas_dict = executar_experimento_hc_bl(
            excel_path=excel_path, output_dir=out_dir, salvar_csv=True, verbose=True
        )

    # if args.exp in ["all", "hc_buscas_locais"]:
    #     print("\n>>> [2/7] Executando Heurísticas Construtivas + Buscas Locais Individuais...")
    #     executar_experimento_hc_buscas_locais(
    #         excel_path=excel_path, output_dir=out_dir, salvar_csv=True, verbose=True
    #     )

    if args.exp in ["all", "hc_pipe_vnd"]:
        print("\n>>> [2/6] Executando Heurísticas Construtivas + Pipe-VND...")
        executar_experimento_hc_pipe_vnd(
            excel_path=excel_path, output_dir=out_dir, salvar_csv=True, verbose=True
        )

    if args.exp in ["all", "hc_vnd", "hc_basic_vnd"]:
        print("\n>>> [3/6] Executando Heurísticas Construtivas + Basic-VND...")
        _, df_placar_vnd, _ = executar_experimento_hc_basic_vnd(
            excel_path=excel_path, output_dir=out_dir, salvar_csv=True, verbose=True
        )

    if args.exp in ["all", "gvns"]:
        print("\n>>> [4/6] Executando GVNS...")
        df_gvns = executar_experimento_gvns(
            df_placar_hc_bl=df_placar_bl,
            seeds=seeds,
            alvos_ids=alvos_ids,
            excel_path=excel_path,
            output_dir=out_dir,
            salvar_csv=True,
            verbose=True,
        )

    if args.exp in ["all", "ga_memetico"]:
        print("\n>>> [5/6] Executando GA vs Memético+VND...")
        resultados_ga_memetico, df_ga_memetico, df_ga, gf_memetico = (
            executar_experimento_ga_memetico(
                instancias_selecionadas=alvos_inst,
                seeds=seeds,
                rotas_dict=rotas_dict,
                excel_path=excel_path,
                output_dir=out_dir,
                salvar_csv=True,
                verbose=True,
            )
        )

    if args.exp in ["all", "grasp", "grasp_mean", "grasp_m_a"]:
        print("\n>>> [5/6] Executando GRASPs...")
        if args.exp == "grasp_mean":
            variantes_grasp = {"mean": None}
        elif args.exp == "grasp_m_a":
            variantes_grasp = {"mean_alpha": GRASP_ALPHA_MEAN}
        else:
            variantes_grasp = None

        df_grasp = executar_experimento_grasp(
            variantes=variantes_grasp,
            seeds=seeds,
            alvos_ids=alvos_ids,
            excel_path=excel_path,
            output_dir=out_dir,
            salvar_csv=True,
            verbose=True,
        )

    if args.exp in ["all", "grasp_gvns"]:
        print("\n>>> [5/6] Executando GRASP + GVNS...")
        df_grasp_gvns = executar_experimento_grasp_gvns(
            seeds=seeds, alvos_ids=alvos_ids, excel_path=excel_path, output_dir=out_dir
        )

    if args.exp in ["all", "consolidado"]:
        print("\n>>> [6/6] Consolidando Resultados...")
        if df_placar_bl is None:
            bl_latest = out_dir / "resultados_hc_buscas_locais_latest.csv"
            if bl_latest.exists():
                df_placar_bl = pd.read_csv(bl_latest)
        if df_placar_vnd is None:
            vnd_latest = out_dir / "resultados_hc_bvnd_latest.csv"
            if vnd_latest.exists():
                df_placar_vnd = pd.read_csv(vnd_latest)
        if df_gvns is None and (out_dir / "resultados_experimentais_gvns.csv").exists():
            df_gvns = pd.read_csv(out_dir / "resultados_experimentais_gvns.csv")
        if (
            df_ga_memetico is None
            and (out_dir / "resultados_comparativo_ga_memetico.csv").exists()
        ):
            df_ga_memetico = pd.read_csv(
                out_dir / "resultados_comparativo_ga_memetico.csv"
            )
        if (
            df_grasp is None
            and (out_dir / "resultados_experimentais_grasp.csv").exists()
        ):
            df_grasp = pd.read_csv(out_dir / "resultados_experimentais_grasp.csv")
        if (
            df_grasp_gvns is None
            and (out_dir / "resultados_experimentais_grasp_gvns.csv").exists()
        ):
            df_grasp_gvns = pd.read_csv(
                out_dir / "resultados_experimentais_grasp_gvns.csv"
            )

        df_cons = consolidar_resultados(
            df_placar_bl=df_placar_bl,
            df_placar_vnd=df_placar_vnd,
            df_gvns=df_gvns,
            df_ga_memetico=df_ga_memetico,
            df_grasp_gvns=df_grasp_gvns,
            output_dir=out_dir,
            salvar=True,
            verbose=True,
        )
        df_compacto = _gerar_consolidado_compacto(
            df_cons=df_cons,
            out_dir=out_dir,
            df_gvns=df_gvns,
            df_ga_memetico=df_ga_memetico,
            df_grasp=df_grasp,
            df_grasp_gvns=df_grasp_gvns,
        )
        print("\n--- Resumo Final Consolidado ---")
        print(
            df_cons[
                [
                    "Instância",
                    "HC+BL Melhor",
                    "HC+VND Melhor",
                    "GA Melhor",
                    "Memético+VND Melhor",
                    "GVNS Melhor",
                    "GRASP+GVNS Melhor",
                ]
            ]
        )
        print("\n--- Resumo Compactado (primeiras linhas) ---")
        print(df_compacto.head(15).to_string(index=False))

    print("\nConcluído com sucesso!")


def _parse_media_desvio(valor: object) -> tuple[float, float]:
    """Extrai (média, desvio padrão) de strings no formato 'média ± desvio'."""
    texto = str(valor)
    if "±" in texto:
        media_str, desvio_str = texto.split("±", 1)
        return float(media_str.strip()), float(desvio_str.strip())
    num = float(texto)
    return num, 0.0


def _parse_freq(valor: object) -> int:
    """Extrai inteiro de strings de frequência no formato '18x' ou numérico."""
    if pd.isna(valor):
        return 0
    return int(str(valor).strip().rstrip("xX"))


def _gerar_consolidado_compacto(
    df_cons: pd.DataFrame,
    out_dir: Path,
    df_gvns: pd.DataFrame | None = None,
    df_ga_memetico: pd.DataFrame | None = None,
    df_grasp: pd.DataFrame | None = None,
    df_grasp_gvns: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Gera versão compactada por instância e abordagem com métricas resumidas."""
    freq_ga: dict[str, int] = {}
    freq_mem: dict[str, int] = {}
    if df_ga_memetico is not None:
        for _, row in df_ga_memetico.iterrows():
            inst = str(row["Instância"])
            if "GA Freq. Melhor" in row:
                freq_ga[inst] = _parse_freq(row["GA Freq. Melhor"])
            if "Memético+VND Freq. Melhor" in row:
                freq_mem[inst] = _parse_freq(row["Memético+VND Freq. Melhor"])
            elif "Memético Freq. Melhor" in row:
                freq_mem[inst] = _parse_freq(row["Memético Freq. Melhor"])

    freq_gvns: dict[str, int] = {}
    if df_gvns is not None and "GVNS Freq. Melhor" in df_gvns.columns:
        col_inst = "Instância" if "Instância" in df_gvns.columns else "Nome_Instancia"
        for _, row in df_gvns.iterrows():
            raw_inst = str(row[col_inst])
            inst = MAPPER_TAGS.get(raw_inst, raw_inst)
            freq_gvns[inst] = _parse_freq(row["GVNS Freq. Melhor"])

    freq_grasp_gvns: dict[str, int] = {}
    if df_grasp_gvns is not None and "GRASP+GVNS Freq. Melhor" in df_grasp_gvns.columns:
        col_inst = (
            "Instância"
            if "Instância" in df_grasp_gvns.columns
            else "Nome_Instancia"
        )
        for _, row in df_grasp_gvns.iterrows():
            raw_inst = str(row[col_inst])
            inst = MAPPER_TAGS.get(raw_inst, raw_inst)
            freq_grasp_gvns[inst] = _parse_freq(row["GRASP+GVNS Freq. Melhor"])

    grasp_por_inst: dict[str, list[dict]] = {}
    if df_grasp is not None:
        for _, row in df_grasp.iterrows():
            raw_inst = str(row["Instância"])
            inst = MAPPER_TAGS.get(raw_inst, raw_inst)
            grasp_por_inst.setdefault(inst, []).append(
                {
                    "abordagem": f"GRASP ({row['Variante']})",
                    "melhor": float(row["Melhor Custo"]),
                    "media": float(row["Custo Médio"]),
                    "desvio": float(row["Desvio Padrão"]),
                    "freq_local": _parse_freq(row["Freq. Melhor Local"]),
                }
            )

    linhas: list[dict] = []
    for _, row in df_cons.iterrows():
        inst = str(row["Instância"])
        ga_media, ga_std = _parse_media_desvio(row["GA Custo Médio"])
        mem_media, mem_std = _parse_media_desvio(row["Memético+VND Custo Médio"])
        gvns_media, gvns_std = _parse_media_desvio(row["GVNS Custo Médio"])

        registros = [
            {
                "abordagem": "HC+BL",
                "melhor": float(row["HC+BL Melhor"]),
                "media": float(row["HC+BL Melhor"]),
                "desvio": 0.0,
                "freq_local": 1,
            },
            {
                "abordagem": "HC+VND",
                "melhor": float(row["HC+VND Melhor"]),
                "media": float(row["HC+VND Melhor"]),
                "desvio": 0.0,
                "freq_local": 1,
            },
            {
                "abordagem": "GA",
                "melhor": float(row["GA Melhor"]),
                "media": ga_media,
                "desvio": ga_std,
                "freq_local": freq_ga.get(inst, 0),
            },
            {
                "abordagem": "Memético+VND",
                "melhor": float(row["Memético+VND Melhor"]),
                "media": mem_media,
                "desvio": mem_std,
                "freq_local": freq_mem.get(inst, 0),
            },
            {
                "abordagem": "GVNS",
                "melhor": float(row["GVNS Melhor"]),
                "media": gvns_media,
                "desvio": gvns_std,
                "freq_local": freq_gvns.get(inst, 0),
            },
        ]
        if pd.notna(row.get("GRASP+GVNS Melhor")):
            grasp_gvns_media, grasp_gvns_std = _parse_media_desvio(
                row["GRASP+GVNS Custo Médio"]
            )
            registros.append(
                {
                    "abordagem": "GRASP+GVNS",
                    "melhor": float(row["GRASP+GVNS Melhor"]),
                    "media": grasp_gvns_media,
                    "desvio": grasp_gvns_std,
                    "freq_local": freq_grasp_gvns.get(inst, 0),
                }
            )
        registros.extend(grasp_por_inst.get(inst, []))

        melhor_conhecido = min(r["melhor"] for r in registros)
        for r in registros:
            atingiu_conhecido = math.isclose(
                r["melhor"], melhor_conhecido, rel_tol=1e-7, abs_tol=1e-4
            )
            linhas.append(
                {
                    "Instância": inst,
                    "Abordagem": r["abordagem"],
                    "Melhor Valor": round(r["melhor"], 2),
                    "Valor Médio": round(r["media"], 2),
                    "Desvio Padrão": round(r["desvio"], 2),
                    "Vezes Melhor Conhecido": r["freq_local"]
                    if atingiu_conhecido
                    else 0,
                    "Vezes Ótimo Local": r["freq_local"],
                }
            )

    df_compacto = pd.DataFrame(linhas)
    compacto_csv = out_dir / "resultados_consolidados_compacto.csv"
    df_compacto.to_csv(compacto_csv, index=False)
    print(f" - CSV compactado: {compacto_csv}")
    return df_compacto


if __name__ == "__main__":
    main()
