"""Clorofila-a por pixel na faixa costeira: média e diferença entre meses com e sem onda de
calor marinha (mapas da página Clorofila-a do atlas).

Usa os mesmos critérios do resultado principal por trecho: pixels da faixa costeira a mais de
cerca de 10 km da costa, anomalia de log10 em relação à climatologia mensal (aqui, a do
próprio pixel), mês com onda de calor = 15 dias ou mais em evento no trecho do pixel (linha de
base 1982 a 2011), sem defasagem. A diferença é a das medianas da anomalia (meses com menos
meses sem), convertida em % da concentração. É descritiva: não há teste estatístico por pixel.
Gera:
  - outputs/tabelas/clorofila_por_pixel.csv: uma linha por pixel, com a clorofila-a média
    geométrica (mg m-3), os meses com dado e a diferença em log10 e em %.
No terminal: barra de progresso por trecho e um resumo por trecho (pixels, mediana da
diferença entre os pixels e porcentagem de pixels com diferença negativa).
Uso:  python scripts/clorofila_por_pixel.py
"""

from mhwceara import clorofila, dados, deteccao, trechos
from mhwceara.config import PASTAS, PERIODO_BASE

print("lendo a clorofila-a e classificando os pixels em trechos (pode levar alguns segundos)...")
chl = dados.ler_clorofila()
limite = trechos.ler_limite(trechos.baixar_limite(progresso=False))
pixels = clorofila.classificar_pixels(chl, limite)

print("detectando as ondas de calor por trecho (linha de base 1982 a 2011)...")
sst = trechos.serie_por_trecho(dados.ler_oisst(), trechos.ler_celulas())
eventos = deteccao.detectar_por_trecho(sst, PERIODO_BASE)
dias = {t: clorofila.dias_em_evento_por_mes(r["clim"], r["eventos"]) for t, r in eventos.items()}

tabela = clorofila.resposta_por_pixel(chl, pixels, dias)

PASTAS.tabelas.mkdir(parents=True, exist_ok=True)
arquivo = PASTAS.tabelas / "clorofila_por_pixel.csv"
tabela.round({"chl_media_geometrica": 4, "diferenca_log10": 4, "variacao_percentual": 2}).to_csv(
    arquivo, index=False
)

resumo = tabela.groupby("trecho", sort=False).agg(
    pixels=("lat", "size"),
    pixels_com_diferenca=("variacao_percentual", "count"),
    chl_mediana_mg_m3=("chl_media_geometrica", "median"),
    diferenca_mediana_pct=("variacao_percentual", "median"),
    pixels_negativos_pct=("variacao_percentual", lambda s: (s.dropna() < 0).mean() * 100),
)
print("\n== Resumo por trecho (diferença: meses com onda de calor menos meses sem, em %)")
print(resumo.round(2).to_string())
print(f"\ngravado: {arquivo}")
