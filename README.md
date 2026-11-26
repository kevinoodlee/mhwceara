# mhwceara

Pacote em Python para detectar e caracterizar ondas de calor marinhas (MHW) e avaliar a
resposta da clorofila-a a esses eventos, a partir de dados públicos de satélite. O estudo
de caso é o litoral do Ceará, dividido em três trechos (oeste, central e leste).

- Detecção pela definição de Hobday et al. (2016): 5 dias ou mais com temperatura da
  superfície do mar (TSM) acima do percentil 90 de uma climatologia de 30 anos.
- TSM diária: NOAA OISST v2.1 (0,25°, 1982 a 2025).
- Clorofila-a: ESA OC-CCI v6.0 (4 km, mensal, set. 1997 a dez. 2022).

Projeto final do Space Tech Bootcamp 2026 (Future Tech Leaders Brasil).

**Atlas interativo:** https://kevinoodlee.github.io/mhwceara/

## Principais resultados

Resultados de 1982 a 2025 nos três trechos do litoral (linha de base 1982 a 2011).

- **Aumento das ondas de calor.** Os dias em onda de calor passaram de 5,3 a 10,5 por ano em
  1982–2003 para 70,3 a 74,1 por ano em 2004–2025. A tendência é de +13 a +18 dias por ano a
  cada década (teste de Mann-Kendall com correção para autocorrelação, p < 0,001).
- **Atribuição ao aquecimento.** A TSM aqueceu +0,20 a +0,22 °C por década. Sem a tendência
  linear da TSM, o aumento das ondas de calor desaparece: ele é explicado pelo aquecimento de
  longo prazo.
- **Validação.** Os quatro anos com branqueamento de corais registrado no Ceará (2010, 2020,
  2023 e 2024) são os quatro anos com mais dias em onda de calor nos três trechos.
- **Maior evento.** Do fim de dezembro de 2023 a julho de 2024, com 198 a 204 dias e pico de 1,8 a 1,9 °C
  acima da climatologia em abril de 2024.
- **Clorofila-a.** Nos meses com onda de calor, a clorofila-a foi 1,5% a 3,6% menor, com
  direção consistente entre trechos, análises de sensibilidade e pixels, mas sem significância
  estatística (p de 0,10 a 0,54), provavelmente pelo número reduzido de meses com evento.

## Situação

Versão do projeto final do bootcamp concluída. Próximo passo possível: projeções de ondas de
calor com modelos do CMIP6.

- [x] Estrutura do pacote e testes automatizados
- [x] Módulo de detecção (`mhwceara.deteccao`), validado com séries sintéticas
- [x] Scripts de download dos dados
- [x] Conferência e consolidação dos dados
- [x] Divisão do litoral em trechos e métricas por trecho
- [x] Validação com registros de branqueamento de corais e sensibilidade à linha de base
- [x] Teste de tendência (Mann-Kendall com correção para autocorrelação)
- [x] Resposta da clorofila-a
- [x] Mapas por célula (TSM) e por pixel (clorofila-a)
- [x] Atlas interativo no GitHub Pages

## Estrutura

```
src/mhwceara/   código do pacote
  config.py       caixa de estudo, períodos, trechos e pastas
  dados.py        download, conferência, consolidação e leitura dos dados
  deteccao.py     climatologia, detecção de eventos e métricas
  trechos.py      faixa costeira e divisão do litoral em trechos
  clorofila.py    série de clorofila-a por trecho, anomalia e resposta às ondas de calor
  figuras.py      estilo dos gráficos e mapas
  atlas.py        gráficos e mapas interativos (Plotly) e tabelas do atlas
tests/          testes automatizados (séries sintéticas com eventos conhecidos)
scripts/        ordens de execução (cada script chama funções do pacote)
data/raw/       dados brutos (não versionados)
data/processed/ dados processados (não versionados)
notebooks/      análise exploratória
outputs/        figuras e tabelas
atlas/          páginas do atlas (Quarto)
docs/           atlas renderizado, publicado pelo GitHub Pages
```

## Instalação

Requer Python 3.10 ou superior.

```
git clone https://github.com/kevinoodlee/mhwceara.git
cd mhwceara
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows (PowerShell)
# source .venv/bin/activate      # Linux ou macOS
python -m pip install -e ".[dev]"
python -m pytest
```

O último comando roda os testes; nenhum deve falhar.

## Uso do pacote

```python
from mhwceara import climatologia, detectar_eventos, metricas_anuais

clim = climatologia(serie_tsm, periodo_base=(1982, 2011))  # serie_tsm: pandas.Series diária
eventos = detectar_eventos(clim)        # um evento por linha: início, fim, duração, intensidades
anual = metricas_anuais(eventos, clim)  # por ano: eventos, dias em onda de calor, duração, intensidade
```

As mesmas funções podem ser usadas para outra região, passando outra caixa:

```python
from mhwceara import dados
from mhwceara.config import Caixa

dados.baixar_oisst(caixa=Caixa(lat_sul=-10, lat_norte=-6, lon_oeste=-36, lon_leste=-32),
                   anos=range(2000, 2021), regiao="pernambuco")
```

## Reprodução dos dados

Os scripts baixam apenas o recorte da área de estudo (8°S a 0°, 44°O a 34°O). Não é
necessário cadastro em nenhuma das fontes.

```
python scripts/testar_acesso.py       # testa o acesso às fontes (cerca de 1 min)
python scripts/baixar_oisst.py        # TSM diária, 44 arquivos anuais (cerca de 1 h; ~22 MB)
python scripts/baixar_clorofila.py    # clorofila-a mensal, 304 arquivos (cerca de 25 min; ~27 MB)
```

Os scripts retomam de onde pararam: arquivos já baixados e válidos são pulados.

Depois do download:

```
python scripts/conferir_dados.py      # confere e junta as séries em data/processed/
python scripts/mapa_area_estudo.py    # faixa costeira, trechos e mapa da área de estudo
python scripts/detectar_eventos.py    # ondas de calor por trecho e validação com o branqueamento
python scripts/sensibilidade_linha_de_base.py   # períodos-base e série sem tendência
python scripts/tendencias.py          # teste de Mann-Kendall e inclinação de Sen
python scripts/resposta_clorofila.py  # resposta da clorofila-a às ondas de calor
python scripts/metricas_por_celula.py # ondas de calor em cada célula (mapas do atlas)
python scripts/clorofila_por_pixel.py # clorofila-a por pixel (mapas do atlas)
```

## Atlas

O [atlas](https://kevinoodlee.github.io/mhwceara/) é um site do [Quarto](https://quarto.org)
com gráficos e mapas interativos do Plotly. Ele lê as tabelas de `outputs/tabelas/` e é
gravado em `docs/`, publicado pelo GitHub Pages. Para gerá-lo de novo:

```
python -m pip install -e ".[atlas]"   # Plotly e Jupyter
quarto render atlas                   # gera o site em docs/
```

## Desenvolvimento

```
python -m pytest           # testes
ruff format .              # formata o código
ruff check --fix .         # aponta e corrige problemas (imports sem uso, ordem dos imports etc.)
```

## Dados e citação

| Dado | Fonte | Citação |
|---|---|---|
| TSM diária OISST v2.1 | NOAA PSL | HUANG, B. et al. *Journal of Climate*, v. 34, n. 8, p. 2923-2939, 2021. |
| Clorofila-a OC-CCI v6.0 | ESA, via [CEDA](https://catalogue.ceda.ac.uk/uuid/b0ec72a28b6a4829a33ed9adc215d5bc) | Conforme os termos de uso da ESA indicados no catálogo do CEDA. |
| Limite do Ceará e dos estados (CE_UF_2025, BR_UF_2025) | IBGE | IBGE, Malha Municipal 2025. |
| Linha de costa dos mapas de localização | Natural Earth (via Plotly) | Domínio público. |

## Licença

O código é distribuído sob a licença MIT (ver `LICENSE`). Os dados não fazem parte do
repositório e seguem os termos de uso de cada fonte.