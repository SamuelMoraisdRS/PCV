import ast
import csv
from dataclasses import dataclass
import html
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import folium
from geopy.geocoders import Nominatim

from src.visualizer.config import CACHE_FILE, CIDADES_RN

DEFAULT_RESULTS_CSV = (
    Path(__file__).resolve().parents[1]
    / "results"
    / "resultados_experimentais_gvns.csv"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "mapas"
DEFAULT_GEO_CACHE_DIR = Path(__file__).resolve().parent / "data"
RN_GEOJSON_PATH = DEFAULT_GEO_CACHE_DIR / "rn_municipios.geojson"

IBGE_RN_MUNICIPIOS_URL = (
    "https://servicodados.ibge.gov.br/api/v3/malhas/estados/RN"
    "?formato=application/vnd.geo+json&intrarregiao=municipio"
)


# WARN : Overengineering(?)
@dataclass(frozen=True)
class SolucaoInstancia:
    """Representa o nome da instância e a melhor rota encontrada."""

    instancia: str
    caminho: list[int]


# HACK : Usando o arquivo do GVNS por que ele conseguiu os melhores valores para
# todas as instâncias. Gambiarra com alto acoplamento.
# TODO : Refatorar
def carregar_melhores_caminhos(
    csv_path: str | Path = DEFAULT_RESULTS_CSV,
) -> list[SolucaoInstancia]:
    """Lê o CSV de resultados e retorna cada instância com sua melhor rota"""
    caminho_csv = Path(csv_path)
    if not caminho_csv.is_file():
        raise FileNotFoundError(f"Arquivo CSV não encontrado: {caminho_csv}")

    solucoes: list[SolucaoInstancia] = []
    with caminho_csv.open("r", encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas_necessarias = {"ID", "Melhor Rota Encontrada"}
        if not leitor.fieldnames or not colunas_necessarias.issubset(leitor.fieldnames):
            raise ValueError(
                f"CSV deve conter as colunas {sorted(colunas_necessarias)}: {caminho_csv}"
            )

        for linha in leitor:
            instancia = linha["ID"].strip()
            rota_bruta = ast.literal_eval(linha["Melhor Rota Encontrada"].strip())
            if not isinstance(rota_bruta, list) or not all(
                isinstance(ref, int) for ref in rota_bruta
            ):
                raise ValueError(
                    f"Rota inválida para a instância '{instancia}': {rota_bruta}"
                )
            solucoes.append(SolucaoInstancia(instancia=instancia, caminho=rota_bruta))

    return solucoes


def obter_coordenadas(caminho_ids: list[int]) -> dict[int, tuple[float, float]]:
    """
    Consulta coordenadas das cidades usando cliente Nominatim. Usa cache.
    NOTE : Passível de concorrência
    """
    cache: dict[int, tuple[float, float]] = {}
    caminho_cache = Path(CACHE_FILE)

    if caminho_cache.exists():
        with caminho_cache.open("r", encoding="utf-8") as f:
            cache = {int(k): tuple(v) for k, v in json.load(f).items()}

    geolocator = Nominatim(user_agent="visualizador_rotas_rn_app")
    atualizou = False

    for ref in set(caminho_ids):
        if ref not in CIDADES_RN:
            raise ValueError(f"Referência inválida: {ref} não pertence a config.py")

        if ref not in cache:
            nome_cidade = CIDADES_RN[ref]
            query = f"{nome_cidade}, Rio Grande do Norte, Brasil"
            loc = geolocator.geocode(query, timeout=10)
            if loc is None:
                raise RuntimeError(f"Não foi possível localizar: {query}")
            cache[ref] = (loc.latitude, loc.longitude)
            atualizou = True
            time.sleep(1)  # NOTE : Rate limit do Nominatim

    if atualizou:
        caminho_cache.parent.mkdir(parents=True, exist_ok=True)
        with caminho_cache.open("w", encoding="utf-8") as f:
            json.dump(
                {str(k): list(v) for k, v in cache.items()},
                f,
                ensure_ascii=False,
                indent=2,
            )

    return cache


def obter_malha_rn_geojson(
    geojson_path: str | Path = RN_GEOJSON_PATH,
    url: str = IBGE_RN_MUNICIPIOS_URL,
    forcar_download: bool = False,
) -> Path:
    """Baixa e salva em cache local o GeoJson do RN (com malha municipal) via API do IBGE."""
    destino = Path(geojson_path)
    if destino.is_file() and not forcar_download:
        return destino

    destino.parent.mkdir(parents=True, exist_ok=True)
    req = Request(
        url,
        headers={
            "Accept": "application/vnd.geo+json, application/json",
            "User-Agent": "visualizador_rotas_rn_app/1.0",
        },
    )

    try:
        with urlopen(req, timeout=30) as resp:
            conteudo = resp.read().decode("utf-8")
    except (HTTPError, URLError, TimeoutError) as exc:
        raise RuntimeError(f"Falha ao baixar malha do RN: {exc}") from exc

    dados = json.loads(conteudo)
    with destino.open("w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False)

    return destino


def _adicionar_titulo_mapa(mapa: folium.Map, titulo: str) -> None:
    """Adiciona título no topo do mapa html."""
    titulo_seguro = html.escape(titulo)
    titulo_html = f"""
    <div style="
        position: fixed;
        top: 12px;
        left: 50%;
        transform: translateX(-50%);
        z-index: 9999;
        background-color: rgba(255, 255, 255, 0.94);
        padding: 8px 18px;
        border-radius: 8px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25);
        font-family: Arial, sans-serif;
        font-size: 16px;
        font-weight: bold;
        color: #0f172a;
    ">
        {titulo_seguro}
    </div>
    """
    mapa.get_root().html.add_child(folium.Element(titulo_html))


def _adicionar_malha_rn(
    mapa: folium.Map,
    geojson_path: Path,
    mostrar_divisao_municipal: bool = False,
    cor_limites: str = "#0f172a",
    peso_limites: float = 2.5,
    cor_realce: str = "#f59e0b",
    opacidade_realce: float = 0.12,
) -> None:
    """
    Sobrepõe o GeoJson do RN sobre as camadas do WorldStreetMap para destacar
    os limites do estado.
    """
    with geojson_path.open("r", encoding="utf-8") as f:
        dados_geo = json.load(f)

    def estilo_municipios(_feature: dict) -> dict:
        if mostrar_divisao_municipal:
            return {
                "color": cor_limites,
                "weight": 0.9,
                "opacity": 0.65,
                "fillColor": cor_realce,
                "fillOpacity": opacidade_realce,
            }
        return {
            "color": cor_limites,
            "weight": 0.0,
            "opacity": 0.0,
            "fillColor": cor_realce,
            "fillOpacity": opacidade_realce,
        }

    folium.GeoJson(
        dados_geo,
        name="Área RN (IBGE)",
        style_function=estilo_municipios,
    ).add_to(mapa)

    # Camada superior de contorno para evidenciar os limites do estado sobre o mapa
    folium.GeoJson(
        dados_geo,
        name="Limites do RN",
        style_function=lambda _: {
            "color": cor_limites,
            "weight": peso_limites,
            "opacity": 0.9,
            "fill": False,
        },
    ).add_to(mapa)


def visualizar_caminho_rn(
    solucao: SolucaoInstancia,
    saida_html: str | Path | None = None,
    tiles: str | None = "Esri.WorldStreetMap",
    usar_malha_ibge: bool = True,
    mostrar_divisao_municipal: bool = False,
    marcadores_leves: bool = True,
) -> Path:
    """
    Gera um mapa html com base no WorldStreetMap e com delimitação dos limites do RN.
    """
    caminho_ids = solucao.caminho
    if len(caminho_ids) < 2:
        raise ValueError("Caminho precisa de pelo menos dois pontos.")

    coords_map = obter_coordenadas(caminho_ids)
    pontos = [coords_map[ref] for ref in caminho_ids]

    mapa = folium.Map(location=[-5.85, -36.5], zoom_start=7, tiles=tiles)
    _adicionar_titulo_mapa(mapa, f"Problema: {solucao.instancia}")

    if usar_malha_ibge:
        geojson_path = obter_malha_rn_geojson()
        _adicionar_malha_rn(
            mapa,
            geojson_path=geojson_path,
            mostrar_divisao_municipal=mostrar_divisao_municipal,
        )

    folium.PolyLine(
        locations=pontos,
        color="#1d4ed8",
        weight=3.5,
        opacity=0.9,
        tooltip="Caminho percorrido",
    ).add_to(mapa)

    for passo, ref in enumerate(caminho_ids, start=1):
        lat, lon = coords_map[ref]
        nome = CIDADES_RN[ref]
        # TODO : Parametrizar estilização
        cor = (
            "green" if passo == 1 else ("red" if passo == len(caminho_ids) else "blue")
        )
        cor_hex = (
            "#15803d"
            if passo == 1
            else ("#b91c1c" if passo == len(caminho_ids) else "#1d4ed8")
        )

        if marcadores_leves:
            folium.CircleMarker(
                location=[lat, lon],
                radius=6,
                color="#0f172a",
                weight=1.2,
                fill=True,
                fill_color=cor_hex,
                fill_opacity=0.9,
                popup=f"<b>Passo {passo}</b> — Ref {ref}: {nome}",
                tooltip=f"{passo}. {nome} ({ref})",
            ).add_to(mapa)
        else:
            folium.Marker(
                location=[lat, lon],
                popup=f"<b>Passo {passo}</b> — Ref {ref}: {nome}",
                tooltip=f"{passo}. {nome} ({ref})",
                icon=folium.Icon(color=cor, icon="info-sign"),
            ).add_to(mapa)

    destino = (
        DEFAULT_OUTPUT_DIR / f"{solucao.instancia}.html"
        if saida_html is None
        else Path(saida_html)
    )
    destino.parent.mkdir(parents=True, exist_ok=True)

    mapa.save(str(destino))
    print(f"Mapa gerado com sucesso em: {destino}")
    return destino


def gerar_mapas_instancias(
    csv_path: str | Path = DEFAULT_RESULTS_CSV,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    tiles: str | None = "Esri.WorldStreetMap",
    usar_malha_ibge: bool = True,
    mostrar_divisao_municipal: bool = False,
    marcadores_leves: bool = True,
) -> list[Path]:
    """Carrega todas as instâncias do CSV e gera um mapa html para cada."""
    if usar_malha_ibge:
        obter_malha_rn_geojson()

    solucoes = carregar_melhores_caminhos(csv_path)
    pasta_saida = Path(output_dir)
    return [
        visualizar_caminho_rn(
            solucao,
            saida_html=pasta_saida / f"{solucao.instancia}.html",
            tiles=tiles,
            usar_malha_ibge=usar_malha_ibge,
            mostrar_divisao_municipal=mostrar_divisao_municipal,
            marcadores_leves=marcadores_leves,
        )
        for solucao in solucoes
    ]


if __name__ == "__main__":
    gerar_mapas_instancias()
