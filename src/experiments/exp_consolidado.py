"""
Experimento / Módulo de Consolidação:
Unifica os resultados de HC+BL, HC+VND, GVNS, GRASP+GVNS, GRASP, GA e Memético+VND,
gerando as tabelas consolidadas finais em CSV e Excel.
"""

from pathlib import Path
import math
import sys
import pandas as pd

# Allow direct execution
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import DEFAULT_RESULTS_DIR, MAPPER_TAGS, MELHORES_VALORES_CONHECIDOS


def _carregar_csv(
    out_dir: Path,
    candidatos: list[str],
    descricao: str,
    obrigatorio: bool = True,
) -> pd.DataFrame | None:
    """Carrega o primeiro CSV correspondente a partir dos padrões informados."""
    for padrao in candidatos:
        if "*" in padrao:
            arquivos = sorted(out_dir.glob(padrao))
            if arquivos:
                return pd.read_csv(arquivos[-1])
        else:
            caminho = out_dir / padrao
            if caminho.exists():
                return pd.read_csv(caminho)

    if obrigatorio:
        raise FileNotFoundError(f"Resultados de {descricao} não encontrados em {out_dir}")
    return None


def _carregar_dataframes(
    out_dir: Path,
    df_placar_bl: pd.DataFrame | None = None,
    df_placar_vnd: pd.DataFrame | None = None,
    df_gvns: pd.DataFrame | None = None,
    df_ga_memetico: pd.DataFrame | None = None,
    df_grasp_gvns: pd.DataFrame | None = None,
    df_grasp: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame | None]:
    """Garante o carregamento dos DataFrames de entrada a partir de out_dir quando ausentes."""
    return {
        "bl": df_placar_bl
        if df_placar_bl is not None
        else _carregar_csv(
            out_dir,
            [
                "resultados_hc_buscas_locais_latest.csv",
                "resultados_hc_buscas_locais_*.csv",
                "resultados_construtivos_BLs_latest.csv",
                "resultados_construtivos_BLs_*.csv",
            ],
            "HC+BL",
        ),
        "vnd": df_placar_vnd
        if df_placar_vnd is not None
        else _carregar_csv(
            out_dir,
            [
                "resultados_hc_bvnd_latest.csv",
                "resultados_hc_bvnd_*.csv",
                "resultados_construtivas_vnd_latest.csv",
                "resultados_construtivas_vnd_*.csv",
            ],
            "HC+VND",
        ),
        "gvns": df_gvns
        if df_gvns is not None
        else _carregar_csv(out_dir, ["resultados_experimentais_gvns.csv"], "GVNS"),
        "ga_memetico": df_ga_memetico
        if df_ga_memetico is not None
        else _carregar_csv(
            out_dir, ["resultados_comparativo_ga_memetico.csv"], "GA/Memético+VND"
        ),
        "grasp_gvns": df_grasp_gvns
        if df_grasp_gvns is not None
        else _carregar_csv(
            out_dir, ["resultados_experimentais_grasp_gvns.csv"], "GRASP+GVNS"
        ),
        "grasp": df_grasp
        if df_grasp is not None
        else _carregar_csv(
            out_dir,
            ["resultados_experimentais_grasp.csv"],
            "GRASP",
            obrigatorio=False,
        ),
    }


def _normalizar_instancia(valor: object) -> str:
    """Converte identificadores de problema para a tag padrão da instância."""
    texto = str(valor)
    return MAPPER_TAGS.get(texto, texto)


def _parse_media_desvio(valor: object) -> tuple[float, float]:
    """Extrai (média, desvio padrão) de strings no formato 'média ± desvio'."""
    texto = str(valor)
    if "±" in texto:
        media_str, desvio_str = texto.split("±", 1)
        return float(media_str.strip()), float(desvio_str.strip())
    return float(texto), 0.0


def _parse_freq(valor: object) -> int:
    """Extrai inteiro de strings de frequência no formato '18x' ou numérico."""
    if pd.isna(valor):
        return 0
    return int(str(valor).strip().rstrip("xX"))


def _formatar_tempo(valor: object) -> str:
    """Formata tempo numérico em segundos com sufixo 's'."""
    if isinstance(valor, (int, float)) and not pd.isna(valor):
        return f"{valor:.3f}s"
    return str(valor)


def _vezes_melhor_conhecido(instancia: str, melhor_valor: float, freq_local: int) -> int:
    """Retorna quantas vezes o melhor valor conhecido foi atingido para a instância."""
    melhor_conhecido = MELHORES_VALORES_CONHECIDOS.get(instancia)
    if melhor_conhecido is None:
        return 0
    atingiu = math.isclose(float(melhor_valor), melhor_conhecido, rel_tol=1e-7, abs_tol=1e-4)
    return int(freq_local) if atingiu else 0


def _criar_registro(
    instancia: str,
    algoritmo: str,
    melhor: float,
    media: float,
    desvio: float,
    tempo_str: str,
    freq_local: int,
    eh_heuristica_unica: bool = False,
) -> dict:
    """Cria registro normalizado para uma combinação (instância, algoritmo)."""
    return {
        "instancia": instancia,
        "algoritmo": algoritmo,
        "melhor": float(melhor),
        "media": float(media),
        "desvio": float(desvio),
        "tempo_str": tempo_str,
        "freq_local": int(freq_local),
        "vezes_melhor_conhecido": _vezes_melhor_conhecido(instancia, melhor, freq_local),
        "eh_heuristica_unica": eh_heuristica_unica,
    }


def _extrair_registros_por_instancia(
    dfs: dict[str, pd.DataFrame | None],
) -> tuple[list[str], list[str], dict[str, dict[str, dict]]]:
    """Extrai registros normalizados indexados por instância e algoritmo."""
    por_instancia: dict[str, dict[str, dict]] = {}
    ordem_instancias: list[str] = []
    algoritmos: list[str] = []

    def registrar(rec: dict) -> None:
        inst = rec["instancia"]
        alg = rec["algoritmo"]
        if inst not in por_instancia:
            por_instancia[inst] = {}
            ordem_instancias.append(inst)
        if alg not in algoritmos:
            algoritmos.append(alg)
        por_instancia[inst][alg] = rec

    # 1. GA e Memético+VND (define a ordem base das instâncias)
    df_ga_mem = dfs["ga_memetico"].copy()
    rename_mem = {
        "Memético Melhor": "Memético+VND Melhor",
        "Memético Custo Médio": "Memético+VND Custo Médio",
        "Memético Tempo Médio (s)": "Memético+VND Tempo Médio (s)",
        "Memético Freq. Melhor": "Memético+VND Freq. Melhor",
    }
    df_ga_mem = df_ga_mem.rename(
        columns={
            k: v
            for k, v in rename_mem.items()
            if k in df_ga_mem.columns and v not in df_ga_mem.columns
        }
    )

    for _, row in df_ga_mem.iterrows():
        inst = _normalizar_instancia(row["Instância"])
        ga_media, ga_std = _parse_media_desvio(row["GA Custo Médio"])
        registrar(
            _criar_registro(
                instancia=inst,
                algoritmo="GA",
                melhor=float(row["GA Melhor"]),
                media=ga_media,
                desvio=ga_std,
                tempo_str=_formatar_tempo(row["GA Tempo Médio (s)"]),
                freq_local=_parse_freq(row.get("GA Freq. Melhor", 0)),
            )
        )
        mem_media, mem_std = _parse_media_desvio(row["Memético+VND Custo Médio"])
        registrar(
            _criar_registro(
                instancia=inst,
                algoritmo="Memético+VND",
                melhor=float(row["Memético+VND Melhor"]),
                media=mem_media,
                desvio=mem_std,
                tempo_str=_formatar_tempo(row["Memético+VND Tempo Médio (s)"]),
                freq_local=_parse_freq(row.get("Memético+VND Freq. Melhor", 0)),
            )
        )

    # 2. HC+BL e HC+VND
    for nome_alg, chave in [("HC+BL", "bl"), ("HC+VND", "vnd")]:
        for _, row in dfs[chave].iterrows():
            inst = _normalizar_instancia(row["Problema"])
            melhor = float(row["Melhor Custo Final"])
            registrar(
                _criar_registro(
                    instancia=inst,
                    algoritmo=nome_alg,
                    melhor=melhor,
                    media=melhor,
                    desvio=0.0,
                    tempo_str=_formatar_tempo(row["Tempo de Execução (s)"]),
                    freq_local=1,
                    eh_heuristica_unica=True,
                )
            )

    # 3. GVNS e GRASP+GVNS
    for nome_alg, chave in [("GVNS", "gvns"), ("GRASP+GVNS", "grasp_gvns")]:
        df_alg = dfs[chave]
        col_inst = "Instância" if "Instância" in df_alg.columns else "Nome_Instancia"
        for _, row in df_alg.iterrows():
            inst = _normalizar_instancia(row[col_inst])
            custo_medio_raw = row[f"{nome_alg} Custo Médio"]
            media, std = _parse_media_desvio(custo_medio_raw)
            registrar(
                _criar_registro(
                    instancia=inst,
                    algoritmo=nome_alg,
                    melhor=float(row[f"{nome_alg} Melhor Custo"]),
                    media=media,
                    desvio=std,
                    tempo_str=_formatar_tempo(row[f"{nome_alg} Tempo Médio (s)"]),
                    freq_local=_parse_freq(row.get(f"{nome_alg} Freq. Melhor", 0)),
                )
            )

    # 4. GRASP (opcional, por variante)
    if dfs["grasp"] is not None:
        for _, row in dfs["grasp"].iterrows():
            inst = _normalizar_instancia(row["Instância"])
            alg = f"GRASP ({row['Variante']})"
            media = float(row["Custo Médio"])
            std = float(row["Desvio Padrão"])
            registrar(
                _criar_registro(
                    instancia=inst,
                    algoritmo=alg,
                    melhor=float(row["Melhor Custo"]),
                    media=media,
                    desvio=std,
                    tempo_str=_formatar_tempo(row["Tempo Médio (s)"]),
                    freq_local=_parse_freq(row.get("Freq. Melhor Local", 0)),
                )
            )

    ordem_canonica = ["HC+BL", "HC+VND", "GA", "Memético+VND", "GVNS", "GRASP+GVNS"]
    algs_ordenados = [a for a in ordem_canonica if a in algoritmos] + [
        a for a in algoritmos if a not in ordem_canonica
    ]
    return ordem_instancias, algs_ordenados, por_instancia


def consolidar_resultados(
    df_placar_bl: pd.DataFrame | None = None,
    df_placar_vnd: pd.DataFrame | None = None,
    df_gvns: pd.DataFrame | None = None,
    df_ga_memetico: pd.DataFrame | None = None,
    df_grasp_gvns: pd.DataFrame | None = None,
    df_grasp: pd.DataFrame | None = None,
    output_dir: str | Path | None = None,
    salvar: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Consolida as métricas dos métodos em um DataFrame padronizado por instância,
    incluindo a contagem de vezes em que o melhor valor conhecido foi atingido.
    """
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    dfs = _carregar_dataframes(
        out_dir=out_dir,
        df_placar_bl=df_placar_bl,
        df_placar_vnd=df_placar_vnd,
        df_gvns=df_gvns,
        df_ga_memetico=df_ga_memetico,
        df_grasp_gvns=df_grasp_gvns,
        df_grasp=df_grasp,
    )
    ordem_instancias, algs, por_instancia = _extrair_registros_por_instancia(dfs)

    linhas: list[dict] = []
    for inst in ordem_instancias:
        regs = por_instancia[inst]
        linha: dict[str, object] = {
            "Instância": inst,
            "Melhor Conhecido": MELHORES_VALORES_CONHECIDOS.get(inst),
        }

        for alg in algs:
            rec = regs.get(alg)
            if rec is not None:
                linha[f"{alg} Melhor"] = rec["melhor"]
        for alg in algs:
            rec = regs.get(alg)
            if rec is not None:
                linha[f"{alg} Vezes Melhor Conhecido"] = rec["vezes_melhor_conhecido"]
        for alg in algs:
            rec = regs.get(alg)
            if rec is not None and not rec["eh_heuristica_unica"]:
                linha[f"{alg} Custo Médio"] = round(rec["media"], 2)
        for alg in algs:
            rec = regs.get(alg)
            if rec is not None and not rec["eh_heuristica_unica"]:
                linha[f"{alg} Desvio Padrão"] = round(rec["desvio"], 2)
        for alg in algs:
            rec = regs.get(alg)
            if rec is not None:
                col_tempo = (
                    f"{alg} Tempo (s)"
                    if rec["eh_heuristica_unica"]
                    else f"{alg} Tempo Médio (s)"
                )
                linha[col_tempo] = rec["tempo_str"]

        linhas.append(linha)

    df_consolidado = pd.DataFrame(linhas)

    if salvar:
        csv_file = out_dir / "resultados_consolidados.csv"
        excel_file = out_dir / "resultados_consolidados.xlsx"
        df_consolidado.to_csv(csv_file, index=False)
        df_consolidado.to_excel(excel_file, index=False)
        if verbose:
            print("Resultados consolidados salvos em:")
            print(f" - CSV:   {csv_file}")
            print(f" - Excel: {excel_file}")

    return df_consolidado


def gerar_consolidado_compacto(
    df_placar_bl: pd.DataFrame | None = None,
    df_placar_vnd: pd.DataFrame | None = None,
    df_gvns: pd.DataFrame | None = None,
    df_ga_memetico: pd.DataFrame | None = None,
    df_grasp_gvns: pd.DataFrame | None = None,
    df_grasp: pd.DataFrame | None = None,
    output_dir: str | Path | None = None,
    salvar: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Gera versão compactada por instância e abordagem com métricas resumidas."""
    out_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    dfs = _carregar_dataframes(
        out_dir=out_dir,
        df_placar_bl=df_placar_bl,
        df_placar_vnd=df_placar_vnd,
        df_gvns=df_gvns,
        df_ga_memetico=df_ga_memetico,
        df_grasp_gvns=df_grasp_gvns,
        df_grasp=df_grasp,
    )
    ordem_instancias, algs, por_instancia = _extrair_registros_por_instancia(dfs)

    linhas: list[dict] = []
    for inst in ordem_instancias:
        regs = por_instancia[inst]
        for alg in algs:
            rec = regs.get(alg)
            if rec is None:
                continue
            linhas.append(
                {
                    "Instância": inst,
                    "Abordagem": alg,
                    "Melhor Valor": round(rec["melhor"], 2),
                    "Valor Médio": round(rec["media"], 2),
                    "Desvio Padrão": round(rec["desvio"], 2),
                    "Vezes Melhor Conhecido": rec["vezes_melhor_conhecido"],
                    "Vezes Ótimo Local": rec["freq_local"],
                }
            )

    df_compacto = pd.DataFrame(linhas)
    if salvar:
        compacto_csv = out_dir / "resultados_consolidados_compacto.csv"
        df_compacto.to_csv(compacto_csv, index=False)
        if verbose:
            print(f" - CSV compactado: {compacto_csv}")
    return df_compacto


if __name__ == "__main__":
    df_res = consolidar_resultados()
    print("\n--- Tabela Consolidada Geral ---")
    print(df_res.to_string(index=False))
