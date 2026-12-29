"""
Master CLI Entrypoint for PCV (Traveling Salesperson Problem) Experiments.
Executes individual or all methods and experimentations.
"""

from pathlib import Path
import argparse
import sys

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DEFAULT_RESULTS_DIR, DEFAULT_EXCEL_PATH, SEEDS
from src.data_loader import get_problem_instances
from src.experiments.exp_hc_bl import executar_experimento_hc_bl
from src.experiments.exp_hc_pipe_vnd import executar_experimento_hc_pipe_vnd
from src.experiments.exp_hc_basic_vnd import executar_experimento_hc_basic_vnd
from src.experiments.exp_gvns import executar_experimento_gvns
from src.experiments.exp_ga_memetico import executar_experimento_ga_memetico
from src.experiments.exp_grasp import executar_experimento_grasp
from src.experiments.exp_grasp_gvns import executar_experimento_grasp_gvns
from src.experiments.exp_consolidado import (
    consolidar_resultados,
    gerar_consolidado_compacto,
)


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
            variantes_grasp = ["mean"]
        elif args.exp == "grasp_m_a":
            variantes_grasp = ["mean_alpha"]
        else:
            variantes_grasp = ["alpha"]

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
            seeds=seeds,
            alvos_ids=alvos_ids,
            excel_path=excel_path,
            output_dir=out_dir,
            verbose=True,
        )

    if args.exp in ["all", "consolidado"]:
        print("\n>>> [6/6] Consolidando Resultados...")
        df_cons = consolidar_resultados(
            df_placar_bl=df_placar_bl,
            df_placar_vnd=df_placar_vnd,
            df_gvns=df_gvns,
            df_ga_memetico=df_ga_memetico,
            df_grasp_gvns=df_grasp_gvns,
            df_grasp=df_grasp,
            output_dir=out_dir,
            salvar=True,
            verbose=True,
        )
        df_compacto = gerar_consolidado_compacto(
            df_placar_bl=df_placar_bl,
            df_placar_vnd=df_placar_vnd,
            df_gvns=df_gvns,
            df_ga_memetico=df_ga_memetico,
            df_grasp_gvns=df_grasp_gvns,
            df_grasp=df_grasp,
            output_dir=out_dir,
            salvar=True,
            verbose=True,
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


if __name__ == "__main__":
    main()
