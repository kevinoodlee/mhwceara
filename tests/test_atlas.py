"""Testes das funções de formatação e de dados do atlas (não exigem o Plotly)."""

import numpy as np
import pandas as pd
import pytest

from mhwceara import atlas


def test_numero_e_valor_p():
    assert atlas.numero(-3.64, 1) == "−3,6"
    assert atlas.numero(0.216, 2, sinal=True) == "+0,22"
    assert atlas.numero(np.nan) == "—"
    assert atlas.p_valor(0.00032) == "< 0,001"
    assert atlas.p_valor(0.1496) == "0,150"
    assert atlas.p_texto(0.00032) == "p < 0,001"
    assert atlas.p_texto(0.1496) == "p = 0,150"
    assert atlas.intervalo([5.3, 10.5, 7.3]) == "5,3 a 10,5"
    assert atlas.intervalo([74.1, 74.1]) == "74,1"


def test_coordenada_e_ordem_trechos():
    assert atlas.coordenada(-3.875, "lat") == "3,875°S"
    assert atlas.coordenada(-38.625, "lon") == "38,625°O"
    assert atlas.ordem_trechos(["leste", "oeste", "central", "leste"]) == [
        "oeste",
        "central",
        "leste",
    ]


def test_poligonos_celulas_no_sentido_horario():
    gj = atlas.poligonos_celulas([-3.875], [-38.625])
    anel = np.array(gj["features"][0]["geometry"]["coordinates"][0])
    assert gj["features"][0]["id"] == "0"
    assert (anel[0] == anel[-1]).all() and len(anel) == 5
    assert np.isclose(anel[:, 0].max() - anel[:, 0].min(), 0.25)
    x, y = anel[:, 0], anel[:, 1]
    area_com_sinal = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
    assert area_com_sinal < 0  # negativa = sentido horário


def test_tabelas_formatadas():
    tend = pd.DataFrame(
        {
            "variante": ["TSM observada"],
            "trecho": ["oeste"],
            "indicador": ["TSM média anual (°C)"],
            "n": [44],
            "tau": [0.67],
            "inclinacao_sen_por_decada": [0.216],
            "p_valor": [0.0],
            "p_valor_sem_correcao": [0.0],
            "fator_correcao": [1.0],
        }
    )
    linha = atlas.tabela_tendencias(tend).iloc[0]
    assert linha["Taxa por década"] == "+0,22" and linha["Valor-p (corrigido)"] == "< 0,001"

    resposta = pd.DataFrame(
        {
            "cenario": ["principal", "escala linear"],
            "trecho": ["oeste", "oeste"],
            "defasagem_meses": [0, 0],
            "diferenca_log10": [-0.0158, np.nan],
            "variacao_percentual": [-3.6, -4.4],
            "p_valor": [0.1496, 0.1174],
        }
    )
    tabela = atlas.tabela_sensibilidade_clorofila(resposta)
    assert list(tabela["Trecho oeste"]) == ["−3,6% (p = 0,150)", "−4,4 p.p. (p = 0,117)"]


def test_contorno_horario():
    shapely = pytest.importorskip("shapely")
    quadrado = shapely.geometry.box(-39, -4, -38, -3)  # criado no sentido anti-horário
    lons, lats = atlas.contorno_horario(quadrado)
    x, y = np.array(lons[:-1], dtype=float), np.array(lats[:-1], dtype=float)
    area_com_sinal = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
    assert lons[-1] is None and area_com_sinal < 0
