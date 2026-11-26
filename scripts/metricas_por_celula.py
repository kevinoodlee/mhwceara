"""Ondas de calor marinhas em cada célula do OISST na caixa de estudo (1982 a 2025).

Aplica a mesma detecção dos trechos (Hobday et al., 2016; período-base 1982 a 2011) à série
diária de cada uma das células oceânicas da caixa, para os mapas do atlas.
Gera:
  - outputs/tabelas/metricas_por_celula.csv: uma linha por célula, com o trecho (se estiver
    na faixa costeira), o número de eventos, a média de dias em onda de calor por ano em
    1982 a 2003 e em 2004 a 2025, a tendência de dias e da TSM (inclinação de Sen por década
    e valor-p de Mann-Kendall corrigido), a intensidade máxima e os dias em onda de calor
    nos anos com branqueamento de corais registrado.
No terminal: barra de progresso por célula e um resumo dentro e fora da faixa costeira.
Uso:  python scripts/metricas_por_celula.py   (cerca de 1 min)
"""

from mhwceara import dados, deteccao, trechos
from mhwceara.config import PASTAS, PERIODO_BASE, PERIODOS_COMPARACAO, REGISTROS_BRANQUEAMENTO

ANOS = tuple(r["ano"] for r in REGISTROS_BRANQUEAMENTO)

print("lendo a TSM diária da caixa de estudo...")
tsm = dados.ler_oisst()
metricas = deteccao.metricas_por_celula(tsm, PERIODO_BASE, PERIODOS_COMPARACAO, ANOS)

celulas = trechos.ler_celulas()[["lat", "lon", "distancia_costa_graus", "na_faixa", "trecho"]]
for tabela in (metricas, celulas):
    tabela["lat"] = tabela["lat"].round(3)
    tabela["lon"] = tabela["lon"].round(3)
metricas = celulas.merge(metricas, on=["lat", "lon"], how="right")
metricas["na_faixa"] = metricas["na_faixa"].fillna(False).astype(bool)

PASTAS.tabelas.mkdir(parents=True, exist_ok=True)
arquivo = PASTAS.tabelas / "metricas_por_celula.csv"
metricas.to_csv(arquivo, index=False)

colunas = [
    f"dias_por_ano_{PERIODOS_COMPARACAO[0][0]}_{PERIODOS_COMPARACAO[0][1]}",
    f"dias_por_ano_{PERIODOS_COMPARACAO[1][0]}_{PERIODOS_COMPARACAO[1][1]}",
    "tendencia_dias_por_decada",
    "tendencia_tsm_por_decada",
]
grupo = metricas["trecho"].fillna("fora da faixa costeira")
print(f"\n== Médias por grupo de células ({len(metricas)} células oceânicas)")
print(metricas.groupby(grupo)[colunas].mean().round(2).to_string())
significativas = (metricas["p_valor_dias"] < 0.05).mean()
print(f"\ncélulas com tendência de dias significativa (p < 0,05): {significativas:.0%}")
print(f"gravado: {arquivo}")
