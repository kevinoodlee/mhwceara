"""Gráficos e mapas interativos (Plotly) e tabelas formatadas para o atlas.

As funções recebem as tabelas gravadas pelos scripts (em ``outputs/tabelas``) e devolvem
figuras do Plotly ou tabelas prontas para exibir. O Plotly é importado só dentro das funções
que desenham, para que o restante do pacote funcione sem ele (instale com
``pip install -e ".[atlas]"``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LIMITES_INTERNOS, TRECHOS
from .figuras import CORES_TRECHOS

COR_FORA = "#d9e4ec"  # oceano fora da faixa costeira
COR_NEUTRA = "#b9c2cb"  # barras sem destaque
COR_EVENTO = "#c0392b"  # meses com onda de calor
COR_SEM_EVENTO = "#5f6b76"  # meses sem onda de calor
MEIA_CELULA = 0.125  # OISST: 0,25°
FONTE_GRAFICOS = "Inter, 'Segoe UI', Arial, sans-serif"  # a mesma fonte do site
COR_TEXTO = "#1e2a38"  # grafite azulado, como o texto do site
COR_TERRA = "#efe9da"  # terra
FONTE_ATLAS = "Elaborado pelo autor com dados do NOAA OISST v2.1"

# camadas do mapa por célula: coluna -> (título, unidade da barra de cores, escala de cores)
CAMADAS_MAPA = {
    "dias_por_ano_1982_2003": (
        "Dias em onda de calor por ano, 1982 a 2003",
        "dias/ano",
        "YlOrRd",
    ),
    "dias_por_ano_2004_2025": (
        "Dias em onda de calor por ano, 2004 a 2025",
        "dias/ano",
        "YlOrRd",
    ),
    "tendencia_dias_por_decada": (
        "Tendência de dias em onda de calor (inclinação de Sen)",
        "dias/ano<br>por década",
        "YlOrRd",
    ),
    "tendencia_tsm_por_decada": (
        "Tendência da TSM média anual (inclinação de Sen)",
        "°C por<br>década",
        "Reds",
    ),
    "dias_2020": ("Dias em onda de calor em 2020", "dias", "YlOrRd"),
    "dias_2024": ("Dias em onda de calor em 2024", "dias", "YlOrRd"),
}

# ---------------------------------------------------------------- formatação (sem Plotly)


def numero(valor, casas: int = 1, sinal: bool = False) -> str:
    """Número com vírgula decimal e sinal de menos tipográfico; vazio vira travessão."""
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return "—"
    texto = f"{valor:+.{casas}f}" if sinal else f"{valor:.{casas}f}"
    return texto.replace("-", "−").replace(".", ",")


def p_valor(valor: float) -> str:
    """Valor-p para exibição: "< 0,001" quando menor que 0,001; senão, 3 casas."""
    if valor is None or np.isnan(valor):
        return "—"
    return "< 0,001" if valor < 0.001 else numero(valor, 3)


def p_texto(valor: float) -> str:
    """Valor-p com o sinal adequado: "p < 0,001" ou "p = 0,150"."""
    texto = p_valor(valor)
    return f"p {texto}" if texto.startswith("<") else f"p = {texto}"


def coordenada(valor: float, eixo: str) -> str:
    """3.875 -> "3,875°S" (eixo "lat") ou "38,625°O" (eixo "lon")."""
    letra = (
        ("S" if valor < 0 else "N") if eixo == "lat" else ("O" if valor < 0 else "L")
    )
    return f"{numero(abs(valor), 3)}°{letra}"


def ordem_trechos(nomes) -> list[str]:
    """Trechos na ordem de oeste para leste, seguidos de outros nomes, se houver."""
    nomes = list(dict.fromkeys(nomes))
    return [t for t in TRECHOS if t in nomes] + [t for t in nomes if t not in TRECHOS]


def contorno(geometria, tolerancia: float = 0.005) -> tuple[list, list]:
    """Longitudes e latitudes do contorno de um polígono ou multipolígono (shapely),
    simplificado, com None separando as partes (formato de linha do Plotly)."""
    simples = geometria.simplify(tolerancia)
    partes = getattr(simples, "geoms", [simples])
    lons: list = []
    lats: list = []
    for parte in partes:
        x, y = parte.exterior.xy
        lons += [*x, None]
        lats += [*y, None]
    return lons, lats


def contorno_horario(geometria, tolerancia: float = 0.01) -> tuple[list, list]:
    """Como ``contorno``, mas com os anéis no sentido horário, para preencher o polígono no
    mapa geográfico do Plotly (no sentido anti-horário, ele preencheria o resto do globo)."""
    from shapely.geometry.polygon import orient

    simples = geometria.simplify(tolerancia)
    partes = getattr(simples, "geoms", [simples])
    lons: list = []
    lats: list = []
    for parte in partes:
        if parte.geom_type != "Polygon" or parte.area < 1e-4:
            continue
        x, y = orient(parte, sign=-1.0).exterior.xy
        lons += [*x, None]
        lats += [*y, None]
    return lons, lats


def tabela_tendencias(tendencias: pd.DataFrame) -> pd.DataFrame:
    """Tabela de tendências (saída de ``scripts/tendencias.py``) formatada para exibição."""
    casas = {"TSM": 2, "dias": 1, "eventos": 2}
    # agrupa por indicador, mantendo a ordem em que aparecem (TSM, dias, eventos)
    ordem = {nome: k for k, nome in enumerate(dict.fromkeys(tendencias["indicador"]))}
    tendencias = tendencias.sort_values(
        "indicador", key=lambda s: s.map(ordem), kind="stable"
    )
    linhas = []
    for _, r in tendencias.iterrows():
        tipo = next((k for k in casas if r["indicador"].startswith(k)), "dias")
        linhas.append(
            {
                "Indicador": r["indicador"],
                "Linha de base": r["variante"],
                "Trecho": r["trecho"],
                "Taxa por década": numero(
                    r["inclinacao_sen_por_decada"], casas[tipo], True
                ),
                "Tau de Kendall": numero(r["tau"], 2),
                "Valor-p (corrigido)": p_valor(r["p_valor"]),
            }
        )
    return pd.DataFrame(linhas)


def tabela_sensibilidade_clorofila(
    resposta: pd.DataFrame, defasagem: int = 0
) -> pd.DataFrame:
    """Variação da clorofila-a nos meses com onda de calor, por cenário e trecho."""
    d = resposta[resposta["defasagem_meses"] == defasagem]
    cenarios = list(dict.fromkeys(d["cenario"]))
    trechos = ordem_trechos(d["trecho"])
    linhas = []
    for cenario in cenarios:
        linha = {"Cenário": cenario}
        for trecho in trechos:
            r = d[(d["cenario"] == cenario) & (d["trecho"] == trecho)].iloc[0]
            unidade = " p.p." if np.isnan(r["diferenca_log10"]) else "%"
            linha[f"Trecho {trecho}"] = (
                f"{numero(r['variacao_percentual'], 1, True)}{unidade} "
                f"(p = {p_valor(r['p_valor'])})"
            )
        linhas.append(linha)
    return pd.DataFrame(linhas)


def tabela_validacao(validacao: pd.DataFrame) -> pd.DataFrame:
    """Anos com branqueamento registrado: dias em onda de calor e posição em cada trecho."""
    trechos = ordem_trechos(
        c.removeprefix("dias_") for c in validacao if c.startswith("dias_")
    )
    linhas = []
    for _, r in validacao.iterrows():
        linha = {"Ano": int(r["ano"]), "Registro": r["registro"], "Fonte": r["fonte"]}
        for t in trechos:
            linha[f"Trecho {t}"] = (
                f"{int(r[f'dias_{t}'])} dias ({int(r[f'posicao_{t}'])}º)"
            )
        linhas.append(linha)
    return pd.DataFrame(linhas)


def exibir(tabela: pd.DataFrame):
    """Tabela sem a coluna de índice, para exibição no atlas."""
    return tabela.style.hide(axis="index")


# ---------------------------------------------------------------- figuras (Plotly)


def _layout_base(fig, titulo: str, altura: int = 480) -> None:
    fig.update_layout(
        title={"text": titulo, "x": 0, "xanchor": "left", "font": {"size": 16}},
        height=altura,
        separators=", ",  # vírgula decimal; milhar sem separador
        template="plotly_white",
        font={"family": FONTE_GRAFICOS, "size": 13, "color": COR_TEXTO},
        margin={"l": 60, "r": 20, "t": 90, "b": 50},
        hoverlabel={"font": {"size": 12}},
    )


def _menu(
    rotulos: list[str], visibilidades: list[list[bool]], titulos=None
) -> list[dict]:
    """Menu suspenso (canto superior esquerdo) que alterna os traços visíveis."""
    botoes = []
    for k, rotulo in enumerate(rotulos):
        args = [{"visible": visibilidades[k]}]
        if titulos is not None:
            args.append({"title.text": titulos[k]})
        botoes.append({"label": rotulo, "method": "update", "args": args})
    return [
        {
            "buttons": botoes,
            "direction": "down",
            "x": 0,
            "xanchor": "left",
            "y": 1.13,
            "yanchor": "top",
            "showactive": True,
        }
    ]


# ---------------------------------------------------------------- mapas (Plotly geo, em SVG)

COR_OCEANO = "#dbe8f1"
COR_COSTA = "#7d8a96"
CIDADES = {  # pontos de referência no mapa: (lat, lon, posição do rótulo)
    "Camocim": (-2.902, -40.841, "bottom center"),
    "Fortaleza": (-3.732, -38.527, "bottom left"),
    "Aracati": (-4.561, -37.769, "bottom left"),
}


def poligonos_celulas(lat, lon, meia: float = MEIA_CELULA) -> dict:
    """GeoJSON com um quadrado por célula; o ``id`` de cada feição é a posição na lista.

    O anel é desenhado no sentido horário, como exige a projeção esférica do Plotly (no
    sentido anti-horário, o polígono seria interpretado como o globo inteiro menos a célula).
    """
    feicoes = []
    for k, (la, lo) in enumerate(zip(lat, lon, strict=True)):
        anel = [
            [lo - meia, la - meia],
            [lo - meia, la + meia],
            [lo + meia, la + meia],
            [lo + meia, la - meia],
            [lo - meia, la - meia],
        ]
        feicoes.append(
            {
                "type": "Feature",
                "id": str(k),
                "properties": {},
                "geometry": {"type": "Polygon", "coordinates": [anel]},
            }
        )
    return {"type": "FeatureCollection", "features": feicoes}


def _rotulo_grau(valor: float, eixo: str) -> str:
    if round(valor, 6) == 0:
        return "0°"
    letra = (
        ("S" if valor < 0 else "N") if eixo == "lat" else ("O" if valor < 0 else "L")
    )
    return f"{abs(valor):.0f}°{letra}"


def _extensao(lat, lon) -> tuple[float, float, float, float]:
    lat, lon = np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
    return (
        lon.min() - MEIA_CELULA,
        lon.max() + MEIA_CELULA,
        lat.min() - MEIA_CELULA,
        lat.max() + MEIA_CELULA,
    )


SOMBRA_TEXTO = (
    "0px 0px 3px white"  # halo branco: o texto fica legível sobre qualquer cor
)


def _com_halo(fonte: dict) -> dict:
    """Acrescenta o halo branco à fonte, se a versão do Plotly tiver essa opção."""
    import plotly.graph_objects as go

    try:
        go.scattergeo.Textfont(shadow=SOMBRA_TEXTO)
    except (ValueError, AttributeError):
        return fonte
    return {**fonte, "shadow": SOMBRA_TEXTO}


def _layout_geo(dominio_x, dominio_y, extensao, costa: bool = True) -> dict:
    """Mapa em projeção de Mercator, com costa e países do Natural Earth (1:50 milhões).

    costa=False omite a linha de costa do Natural Earth, quando a costa do IBGE (máscara de
    terra) é desenhada por cima, para não haver duas linhas de costa.
    """
    x0, x1, y0, y1 = extensao
    grade = {"showgrid": True, "dtick": 1, "gridcolor": "rgba(95, 107, 118, 0.25)"}
    return {
        "domain": {"x": list(dominio_x), "y": list(dominio_y)},
        "projection": {"type": "mercator"},
        "lonaxis": {"range": [x0, x1], **grade},
        "lataxis": {"range": [y0, y1], **grade},
        "resolution": 50,
        "showland": True,
        "landcolor": COR_TERRA,
        "showocean": True,
        "oceancolor": COR_OCEANO,
        "showcoastlines": costa,
        "coastlinecolor": COR_COSTA,
        "coastlinewidth": 0.8,
        "showcountries": True,
        "countrycolor": COR_COSTA,
        "showlakes": False,
        "showframe": True,
        "framecolor": "#5f6b76",
        "framewidth": 1,
        "bgcolor": "white",
    }


def _layout_localizacao(dominio_x, dominio_y) -> dict:
    """Mapa de localização da América do Sul."""
    return {
        "domain": {"x": list(dominio_x), "y": list(dominio_y)},
        "projection": {"type": "mercator"},
        "lonaxis": {"range": [-82, -33]},
        "lataxis": {"range": [-56, 13]},
        "resolution": 110,
        "showland": True,
        "landcolor": "#e4ddcc",
        "showocean": True,
        "oceancolor": COR_OCEANO,
        "showcountries": True,
        "countrycolor": "#aab4bd",
        "coastlinecolor": COR_COSTA,
        "showframe": True,
        "framecolor": "#5f6b76",
        "bgcolor": "white",
    }


def _layout_mapa(fig, titulo: str, altura: int) -> None:
    fig.update_layout(
        title={
            "text": titulo,
            "x": 0,
            "xanchor": "left",
            "y": 0.98,
            "font": {"size": 16},
        },
        height=altura,
        margin={"l": 10, "r": 10, "t": 80, "b": 10},
        separators=", ",
        font={"family": FONTE_GRAFICOS, "size": 13, "color": COR_TEXTO},
        hoverlabel={"font": {"size": 12}},
        paper_bgcolor="white",
        dragmode=False,  # mapa fixo: os rótulos de latitude e longitude ficam na moldura
    )


def _tracos_moldura(extensao, limite, geo: str = "geo", legenda: bool = False):
    """Rótulos de latitude e longitude (com halo branco), contorno do Ceará e cidades."""
    import plotly.graph_objects as go

    x0, x1, y0, y1 = extensao
    # rótulos só nas linhas de grade internas (nas bordas, o texto seria cortado pela moldura)
    lons_t = np.arange(np.ceil(x0 + 0.3), x1 - 0.3 + 1e-6, 1.0)
    lats_t = np.arange(np.ceil(y0 + 0.3), y1 - 0.3 + 1e-6, 1.0)
    rotulos = go.Scattergeo(
        lon=[*lons_t, *[x0 + 0.05] * len(lats_t)],
        lat=[*[y0 + 0.05] * len(lons_t), *lats_t],
        mode="text",
        text=[_rotulo_grau(v, "lon") for v in lons_t]
        + [_rotulo_grau(v, "lat") for v in lats_t],
        textposition=["top center"] * len(lons_t) + ["middle right"] * len(lats_t),
        textfont=_com_halo({"color": "#222222", "size": 11}),
        hoverinfo="skip",
        showlegend=False,
        geo=geo,
    )
    lons, lats = contorno(limite)
    ceara = go.Scattergeo(
        lon=lons,
        lat=lats,
        mode="lines",
        line={"color": "#2b2b2b", "width": 1.6},
        hoverinfo="skip",
        name="limite do Ceará",
        showlegend=legenda,
        geo=geo,
    )
    nomes = list(CIDADES)
    cidades = go.Scattergeo(
        lat=[CIDADES[c][0] for c in nomes],
        lon=[CIDADES[c][1] for c in nomes],
        mode="markers+text",
        text=nomes,
        textposition=[CIDADES[c][2] for c in nomes],
        textfont=_com_halo({"size": 12, "color": "#2b2b2b"}),
        marker={"size": 6, "color": "#2b2b2b"},
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
        geo=geo,
    )
    return [ceara, cidades, rotulos]


def _tracos_terra(estados, geo: str = "geo"):
    """Terra por cima das células (as células de 0,25° junto à costa avançam sobre o
    continente) e divisas estaduais, a partir da malha do IBGE."""
    import plotly.graph_objects as go
    from shapely.ops import unary_union

    lons, lats = contorno_horario(unary_union(estados))
    mascara = go.Scattergeo(
        lon=lons,
        lat=lats,
        mode="lines",
        fill="toself",
        fillcolor=COR_TERRA,
        line={"color": COR_COSTA, "width": 0.8},
        hoverinfo="skip",
        showlegend=False,
        geo=geo,
    )
    lons, lats = [], []
    for estado in estados:
        x, y = contorno(estado, 0.01)
        lons += x
        lats += y
    divisas = go.Scattergeo(
        lon=lons,
        lat=lats,
        mode="lines",
        line={"color": "#a39d8f", "width": 0.6},
        hoverinfo="skip",
        showlegend=False,
        geo=geo,
    )
    return [mascara, divisas]


def _caixa_localizacao(extensao, geo: str):
    import plotly.graph_objects as go

    x0, x1, y0, y1 = extensao
    return go.Scattergeo(
        lon=[x0, x1, x1, x0, x0],
        lat=[y0, y0, y1, y1, y0],
        mode="lines",
        line={"color": "#c0392b", "width": 2.5},
        hoverinfo="skip",
        showlegend=False,
        geo=geo,
    )


def _amostra_legenda(nome: str, cor: str):
    """Traço só para a legenda: um quadrado da cor, fora da área visível do mapa."""
    import plotly.graph_objects as go

    return go.Scattergeo(
        lat=[-60],
        lon=[-150],
        mode="markers",
        marker={"symbol": "square", "size": 14, "color": cor, "line": {"width": 0}},
        name=nome,
        hoverinfo="skip",
    )


def mapa_trechos(
    celulas: pd.DataFrame, limite, estados=None, limites_internos=LIMITES_INTERNOS
):
    """Mapa da área de estudo: células do OISST na faixa costeira, por trecho, com a costa,
    o limite do Ceará, cidades de referência e um mapa de localização."""
    import plotly.graph_objects as go

    faixa = celulas[celulas["na_faixa"]].reset_index(drop=True)
    trechos = ordem_trechos(faixa["trecho"].dropna())
    extensao = _extensao(celulas["lat"], celulas["lon"])
    fig = go.Figure()
    for t in trechos:
        d = faixa[faixa["trecho"] == t]
        cor = CORES_TRECHOS.get(t, "#999999")
        texto = [
            f"trecho {t}<br>{coordenada(la, 'lat')}, {coordenada(lo, 'lon')}<br>"
            f"distância da costa: {numero(dist, 2)}°"
            for la, lo, dist in zip(
                d["lat"], d["lon"], d["distancia_costa_graus"], strict=True
            )
        ]
        fig.add_trace(
            go.Choropleth(
                geojson=poligonos_celulas(d["lat"], d["lon"]),
                locations=[str(k) for k in range(len(d))],
                z=np.ones(len(d)),
                colorscale=[[0, cor], [1, cor]],
                showscale=False,
                marker={"line": {"width": 0.6, "color": "white"}, "opacity": 0.9},
                text=texto,
                hovertemplate="%{text}<extra></extra>",
                name=f"trecho {t}",
            )
        )
        fig.add_trace(_amostra_legenda(f"trecho {t}", cor))
        fig.add_trace(
            go.Scattergeo(
                lat=[d["lat"].max() + 0.45],
                lon=[d["lon"].mean()],
                mode="text",
                text=[f"<b>{t}</b>"],
                textfont=_com_halo({"size": 14, "color": cor}),
                hoverinfo="skip",
                showlegend=False,
            )
        )
    if estados:
        for traco in _tracos_terra(estados):
            fig.add_trace(traco)
    lat_faixa = (faixa["lat"].min() - 0.4, faixa["lat"].max() + 0.2)
    for x in limites_internos:
        fig.add_trace(
            go.Scattergeo(
                lon=[x, x],
                lat=list(lat_faixa),
                mode="lines",
                line={"color": "#2b2b2b", "width": 1, "dash": "dash"},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    for traco in _tracos_moldura(extensao, limite, legenda=True):
        fig.add_trace(traco)
    fig.add_trace(_caixa_localizacao(extensao, "geo2"))
    _layout_mapa(
        fig,
        "Faixa costeira do Ceará e trechos do litoral (células do OISST, 0,25°)",
        640,
    )
    fig.update_layout(
        geo=_layout_geo((0, 0.78), (0, 1), extensao, costa=not estados),
        geo2=_layout_localizacao((0.80, 1.0), (0.62, 1.0)),
        legend={
            "x": 0.80,
            "xanchor": "left",
            "y": 0.56,
            "yanchor": "top",
            "font": {"size": 12},
        },
    )
    return fig


def mapa_celulas(
    metricas: pd.DataFrame,
    limite,
    colunas: list[str],
    titulo: str,
    paineis: list[str] | None = None,
    estados=None,
):
    """Um ou dois mapas lado a lado de métricas por célula, com a mesma escala de cores.

    colunas: colunas de ``metricas`` (ver ``CAMADAS_MAPA`` para unidade e escala de cores);
    paineis: título de cada mapa (padrão: o título da camada em ``CAMADAS_MAPA``);
    estados: geometrias dos estados (``trechos.ler_estados``), para a máscara de terra.
    """
    import plotly.graph_objects as go

    metricas = metricas.reset_index(drop=True)
    extensao = _extensao(metricas["lat"], metricas["lon"])
    geojson = poligonos_celulas(metricas["lat"], metricas["lon"])
    locais = [str(k) for k in range(len(metricas))]
    faixa = np.where(
        metricas["na_faixa"],
        "trecho " + metricas["trecho"].fillna("").astype(str),
        "fora da faixa",
    )
    local = [
        f"{coordenada(la, 'lat')}, {coordenada(lo, 'lon')} ({f})"
        for la, lo, f in zip(metricas["lat"], metricas["lon"], faixa, strict=True)
    ]
    _, unidade, escala = CAMADAS_MAPA[colunas[0]]
    paineis = paineis or [CAMADAS_MAPA[c][0] for c in colunas]
    todos = metricas[colunas].to_numpy(dtype=float)
    zmin = 0.0 if colunas[0].startswith("dias") else float(np.nanmin(todos))
    zmax = float(np.nanmax(todos))

    n = len(colunas)
    largura_painel = 0.86 / n - (0.02 if n > 1 else 0)
    fig = go.Figure()
    for k, coluna in enumerate(colunas):
        geo = "geo" if k == 0 else f"geo{k + 1}"
        x0 = k * (largura_painel + 0.02)
        dominio = (x0, x0 + largura_painel)
        valores = metricas[coluna].to_numpy(dtype=float)
        casas = 2 if "tsm" in coluna else 1
        p = metricas.get("p_valor_tsm" if "tsm" in coluna else "p_valor_dias")
        texto = []
        for i, v in enumerate(valores):
            linha = f"{local[i]}<br>{numero(v, casas)} {unidade.replace('<br>', ' ')}"
            if coluna.startswith("tendencia") and p is not None:
                linha += f"<br>valor-p: {p_valor(p.iloc[i])}"
            texto.append(linha)
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=locais,
                z=valores,
                zmin=zmin,
                zmax=zmax,
                colorscale=escala,
                marker={"line": {"width": 0}},
                text=texto,
                hovertemplate="%{text}<extra></extra>",
                showscale=k == 0,
                colorbar={
                    "title": {"text": unidade},
                    "len": 0.75,
                    "x": 0.88,
                    "xanchor": "left",
                },
                geo=geo,
                name=paineis[k],
            )
        )
        if estados:
            for traco in _tracos_terra(estados, geo):
                fig.add_trace(traco)
        for traco in _tracos_moldura(extensao, limite, geo=geo):
            fig.add_trace(traco)
        fig.update_layout(
            {geo: _layout_geo(dominio, (0, 0.93), extensao, costa=not estados)}
        )
        if n > 1:
            fig.add_annotation(
                text=f"<b>{paineis[k]}</b>",
                x=(dominio[0] + dominio[1]) / 2,
                y=0.95,
                xref="paper",
                yref="paper",
                xanchor="center",
                yanchor="bottom",
                showarrow=False,
                font={"size": 14},
            )
    _layout_mapa(fig, titulo, 470 if n > 1 else 620)
    return fig


def mapa_clorofila(
    pixels: pd.DataFrame,
    limite,
    estados=None,
    limites_internos=LIMITES_INTERNOS,
):
    """Dois mapas lado a lado dos pixels de 4 km da faixa costeira (saída de
    ``clorofila.resposta_por_pixel``): clorofila-a média geométrica (escala logarítmica) e
    diferença entre meses com e sem onda de calor (%, escala divergente centrada em zero)."""
    import plotly.graph_objects as go

    pixels = pixels.reset_index(drop=True)
    lats = np.sort(pixels["lat"].unique())
    meia = float(np.median(np.diff(lats))) / 2 if lats.size > 1 else 1 / 48
    margem = 0.25
    extensao = (
        pixels["lon"].min() - meia - margem,
        pixels["lon"].max() + meia + margem,
        pixels["lat"].min() - meia - margem,
        pixels["lat"].max() + meia + margem,
    )
    geojson = poligonos_celulas(pixels["lat"], pixels["lon"], meia)
    locais = [str(k) for k in range(len(pixels))]
    local = [
        f"{coordenada(la, 'lat')}, {coordenada(lo, 'lon')} (trecho {t})"
        for la, lo, t in zip(
            pixels["lat"], pixels["lon"], pixels["trecho"], strict=True
        )
    ]

    # painel 1: clorofila-a média, em log10, com a barra de cores em mg m-3
    media = pixels["chl_media_geometrica"].to_numpy(dtype=float)
    log_media = np.log10(media)
    marcas = np.array([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    marcas = marcas[
        (marcas >= np.nanmin(media) / 1.5) & (marcas <= np.nanmax(media) * 1.5)
    ]
    texto_media = [
        f"{local[i]}<br>clorofila-a média: {numero(v, 2)} mg m⁻³"
        for i, v in enumerate(media)
    ]
    # painel 2: diferença, em %, com escala simétrica (percentil 95 do valor absoluto)
    variacao = pixels["variacao_percentual"].to_numpy(dtype=float)
    teto = (
        float(np.nanpercentile(np.abs(variacao), 95))
        if np.isfinite(variacao).any()
        else 1
    )
    teto = float(max(np.ceil(teto), 1.0))
    texto_variacao = [
        f"{local[i]}<br>diferença: "
        + (f"{numero(v, 1, True)}%" if np.isfinite(v) else "meses insuficientes")
        + f"<br>meses com dado: {int(c)} com e {int(s)} sem onda de calor"
        for i, (v, c, s) in enumerate(
            zip(
                variacao,
                pixels["meses_com_evento"],
                pixels["meses_sem_evento"],
                strict=True,
            )
        )
    ]
    paineis = [
        {
            "titulo": "Clorofila-a média, 1997 a 2022",
            "z": log_media,
            "texto": texto_media,
            "escala": "Viridis",
            "zmin": float(np.nanmin(log_media)),
            "zmax": float(np.nanmax(log_media)),
            "zmid": None,
            "barra": {
                "title": {"text": "mg m⁻³"},
                "tickvals": list(np.log10(marcas)),
                "ticktext": [numero(m, 2).rstrip("0").rstrip(",") for m in marcas],
            },
            "dominio": (0.0, 0.40),
            "x_barra": 0.41,
        },
        {
            "titulo": "Diferença entre meses com e sem onda de calor",
            "z": variacao,
            "texto": texto_variacao,
            "escala": "BrBG",
            "zmin": -teto,
            "zmax": teto,
            "zmid": 0.0,
            "barra": {"title": {"text": "%"}},
            "dominio": (0.52, 0.92),
            "x_barra": 0.93,
        },
    ]
    lat_faixa = (pixels["lat"].min() - 0.3, pixels["lat"].max() + 0.2)
    fig = go.Figure()
    for k, p in enumerate(paineis):
        geo = "geo" if k == 0 else f"geo{k + 1}"
        fig.add_trace(
            go.Choropleth(
                geojson=geojson,
                locations=locais,
                z=p["z"],
                zmin=p["zmin"],
                zmax=p["zmax"],
                zmid=p["zmid"],
                colorscale=p["escala"],
                marker={"line": {"width": 0}},
                text=p["texto"],
                hovertemplate="%{text}<extra></extra>",
                colorbar={
                    **p["barra"],
                    "len": 0.75,
                    "x": p["x_barra"],
                    "xanchor": "left",
                },
                geo=geo,
                name=p["titulo"],
            )
        )
        if estados:
            for traco in _tracos_terra(estados, geo):
                fig.add_trace(traco)
        for x in limites_internos:
            fig.add_trace(
                go.Scattergeo(
                    lon=[x, x],
                    lat=list(lat_faixa),
                    mode="lines",
                    line={"color": "#2b2b2b", "width": 1, "dash": "dash"},
                    hoverinfo="skip",
                    showlegend=False,
                    geo=geo,
                )
            )
        for traco in _tracos_moldura(extensao, limite, geo=geo):
            fig.add_trace(traco)
        fig.update_layout(
            {geo: _layout_geo(p["dominio"], (0, 0.93), extensao, costa=not estados)}
        )
        fig.add_annotation(
            text=f"<b>{p['titulo']}</b>",
            x=(p["dominio"][0] + p["dominio"][1]) / 2,
            y=0.95,
            xref="paper",
            yref="paper",
            xanchor="center",
            yanchor="bottom",
            showarrow=False,
            font={"size": 14},
        )
    _layout_mapa(
        fig, "Clorofila-a na faixa costeira (ESA OC-CCI v6.0, pixels de 4 km)", 480
    )
    return fig


def dias_por_ano(anual: pd.DataFrame, anos_destaque=()):
    """Dias em onda de calor por ano, com menu de trecho e marca nos anos de destaque."""
    import plotly.graph_objects as go

    trechos = ordem_trechos(anual["trecho"])
    fig = go.Figure()
    for k, t in enumerate(trechos):
        d = anual[anual["trecho"] == t]
        fig.add_trace(
            go.Bar(
                x=d["ano"],
                y=d["dias_onda_calor"],
                marker_color=CORES_TRECHOS.get(t, "#999999"),
                name=f"trecho {t}",
                visible=k == 0,
                customdata=d["n_eventos"],
                hovertemplate="%{x}: %{y} dias (%{customdata} eventos)<extra></extra>",
            )
        )
        marcados = d[d["ano"].isin(anos_destaque)]
        fig.add_trace(
            go.Scatter(
                x=marcados["ano"],
                y=marcados["dias_onda_calor"] + 12,
                mode="markers",
                marker={"symbol": "triangle-down", "size": 10, "color": "#222222"},
                name="ano com branqueamento registrado",
                visible=k == 0,
                hovertemplate="%{x}: branqueamento de corais registrado<extra></extra>",
            )
        )
    n = len(trechos)
    visibilidades = [[i // 2 == k for i in range(2 * n)] for k in range(n)]
    _layout_base(fig, "Dias em onda de calor marinha por ano")
    fig.update_layout(
        updatemenus=_menu([f"trecho {t}" for t in trechos], visibilidades),
        showlegend=True,
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.12},
        yaxis={"title": "dias por ano", "range": [0, 366]},
        xaxis={"dtick": 5},
        bargap=0.15,
    )
    return fig


def linha_do_tempo_eventos(eventos: pd.DataFrame):
    """Eventos por data do pico e intensidade máxima; área do círculo = duração."""
    import plotly.graph_objects as go

    eventos = eventos.copy()
    for c in ("inicio", "fim", "data_pico"):
        eventos[c] = pd.to_datetime(eventos[c])
    maior = float(eventos["duracao"].max())
    fig = go.Figure()
    for t in ordem_trechos(eventos["trecho"]):
        d = eventos[eventos["trecho"] == t]
        dados_hover = np.column_stack(
            [
                d["inicio"].dt.strftime("%d/%m/%Y"),
                d["fim"].dt.strftime("%d/%m/%Y"),
                d["duracao"],
                [numero(v, 2) for v in d["intensidade_maxima"]],
                [numero(v, 1) for v in d["intensidade_cumulativa"]],
            ]
        )
        fig.add_trace(
            go.Scatter(
                x=d["data_pico"],
                y=d["intensidade_maxima"],
                mode="markers",
                name=f"trecho {t}",
                marker={
                    "size": d["duracao"],
                    "sizemode": "area",
                    "sizeref": 2 * maior / 40**2,
                    "sizemin": 3,
                    "color": CORES_TRECHOS.get(t, "#999999"),
                    "opacity": 0.6,
                    "line": {"width": 0.5, "color": "white"},
                },
                customdata=dados_hover,
                hovertemplate=(
                    "%{customdata[0]} a %{customdata[1]} (%{customdata[2]} dias)<br>"
                    "intensidade máxima: %{customdata[3]} °C<br>"
                    "intensidade cumulativa: %{customdata[4]} °C·dia<extra></extra>"
                ),
            )
        )
    _layout_base(
        fig,
        "Ondas de calor marinhas detectadas (área do círculo proporcional à duração)",
    )
    fig.update_layout(
        yaxis={"title": "intensidade máxima (°C acima da climatologia)"},
        xaxis={"title": "data do pico"},
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.12},
    )
    return fig


def ranking_validacao(anual: pd.DataFrame, anos_destaque):
    """Anos ordenados pelos dias em onda de calor, com os anos de destaque em cor."""
    import plotly.graph_objects as go

    trechos = ordem_trechos(anual["trecho"])
    fig = go.Figure()
    for k, t in enumerate(trechos):
        d = anual[anual["trecho"] == t].sort_values("dias_onda_calor", ascending=False)
        destaque = d["ano"].isin(anos_destaque)
        cores = np.where(destaque, CORES_TRECHOS.get(t, "#999999"), COR_NEUTRA)
        posicao = np.arange(1, len(d) + 1)
        fig.add_trace(
            go.Bar(
                x=d["ano"].astype(str),
                y=d["dias_onda_calor"],
                marker_color=cores,
                name=f"trecho {t}",
                visible=k == 0,
                customdata=np.column_stack([posicao, np.where(destaque, "sim", "não")]),
                hovertemplate=(
                    "%{x}: %{y} dias (%{customdata[0]}º)<br>"
                    "branqueamento registrado: %{customdata[1]}<extra></extra>"
                ),
            )
        )
    n = len(trechos)
    visibilidades = [[i == k for i in range(n)] for k in range(n)]
    _layout_base(
        fig,
        "Anos ordenados pelos dias em onda de calor (em cor: anos com branqueamento)",
    )
    fig.update_layout(
        updatemenus=_menu([f"trecho {t}" for t in trechos], visibilidades),
        showlegend=False,
        yaxis={"title": "dias em onda de calor"},
        xaxis={
            "title": "ano (do maior para o menor número de dias)",
            "type": "category",
        },
        bargap=0.1,
    )
    return fig


def resposta_clorofila(resposta: pd.DataFrame, cenario: str = "principal"):
    """Mediana e quartis da anomalia de clorofila-a em meses com e sem onda de calor,
    por trecho e defasagem."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    d = resposta[resposta["cenario"] == cenario]
    trechos = ordem_trechos(d["trecho"])
    fig = make_subplots(
        rows=1,
        cols=len(trechos),
        shared_yaxes=True,
        subplot_titles=[f"trecho {t}" for t in trechos],
        horizontal_spacing=0.04,
    )
    grupos = (("com", "meses com onda de calor", COR_EVENTO, -0.12),)
    grupos += (("sem", "meses sem onda de calor", COR_SEM_EVENTO, 0.12),)
    for col, t in enumerate(trechos, start=1):
        dt = d[d["trecho"] == t].sort_values("defasagem_meses")
        for sufixo, nome, cor, deslocamento in grupos:
            mediana = dt[f"mediana_{sufixo}"]
            dados_hover = np.column_stack(
                [
                    dt[f"meses_{sufixo}_evento"],
                    [numero(v, 1, True) for v in dt["variacao_percentual"]],
                    [p_valor(v) for v in dt["p_valor"]],
                    [numero(v, 3) for v in mediana],
                ]
            )
            fig.add_trace(
                go.Scatter(
                    x=dt["defasagem_meses"] + deslocamento,
                    y=mediana,
                    mode="markers",
                    name=nome,
                    legendgroup=sufixo,
                    showlegend=col == 1,
                    marker={"color": cor, "size": 9},
                    error_y={
                        "type": "data",
                        "symmetric": False,
                        "array": dt[f"q75_{sufixo}"] - mediana,
                        "arrayminus": mediana - dt[f"q25_{sufixo}"],
                        "color": cor,
                        "thickness": 1.5,
                        "width": 4,
                    },
                    customdata=dados_hover,
                    hovertemplate=(
                        f"{nome}: %{{customdata[0]}}<br>mediana: %{{customdata[3]}}<br>"
                        "diferença: %{customdata[1]}% (p = %{customdata[2]})<extra></extra>"
                    ),
                ),
                row=1,
                col=col,
            )
        fig.update_xaxes(
            tickvals=[0, 1, 2],
            ticktext=["0 mês", "1 mês", "2 meses"],
            range=[-0.5, 2.5],
            title_text="defasagem",
            row=1,
            col=col,
        )
    fig.add_hline(y=0, line={"color": "#999999", "width": 1, "dash": "dot"})
    _layout_base(
        fig, "Anomalia de log10 da clorofila-a em meses com e sem onda de calor", 460
    )
    fig.update_yaxes(title_text="anomalia de log10 (mediana e quartis)", row=1, col=1)
    fig.update_layout(
        legend={"orientation": "h", "x": 1, "xanchor": "right", "y": 1.16}
    )
    return fig


def mostrar(fig):
    """Figura do Plotly como HTML para a página do atlas (carrega o Plotly pela CDN)."""
    from IPython.display import HTML

    altura = fig.layout.height or 480
    largura = getattr(
        fig.layout, "width", None
    )  # mapas: tamanho fixo, para manter a escala
    config = {"displaylogo": False, "responsive": largura is None}
    if (
        getattr(fig.layout, "dragmode", None) is False
    ):  # mapas: sem arrastar nem ampliar
        config.update({"scrollZoom": False, "doubleClick": False})
    html = fig.to_html(
        full_html=False,
        include_plotlyjs="cdn",
        config=config,
        default_height=f"{altura}px",
        default_width=f"{largura}px" if largura else "100%",
    )
    return HTML(f'<div style="overflow-x: auto; margin-bottom: 1.2rem">{html}</div>')


def intervalo(valores, casas: int = 1, sinal: bool = False) -> str:
    """Menor e maior valor como texto: "5,3 a 10,5" (ou só um valor, se forem iguais)."""
    valores = [v for v in valores if not np.isnan(v)]
    menor, maior = min(valores), max(valores)
    if numero(menor, casas, sinal) == numero(maior, casas, sinal):
        return numero(menor, casas, sinal)
    return f"{numero(menor, casas, sinal)} a {numero(maior, casas, sinal)}"


def md(texto) -> object:
    """Texto para expressão em linha nas páginas do Quarto (exibido sem aspas)."""
    from IPython.display import Markdown

    return Markdown(str(texto))
