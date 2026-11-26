# mhwceara

Pacote em Python para detectar e caracterizar ondas de calor marinhas (MHW) e avaliar a
resposta da clorofila-a a esses eventos, a partir de dados públicos de satélite. O estudo
de caso é o litoral do Ceará, dividido em três trechos (oeste, central e leste).

- Detecção pela definição de Hobday et al. (2016): 5 dias ou mais com temperatura da
  superfície do mar (TSM) acima do percentil 90 de uma climatologia de 30 anos.
- TSM diária: NOAA OISST v2.1 (0,25°, 1982 a 2025).
- Clorofila-a: ESA OC-CCI v6.0 (4 km, mensal, set. 1997 a dez. 2022).

Projeto final do Space Tech Bootcamp 2026 (Future Tech Leaders Brasil).

## Situação

Em desenvolvimento.

- [x] Estrutura do pacote e testes automatizados
- [x] Módulo de detecção (`mhwceara.deteccao`), validado com séries sintéticas
- [x] Scripts de download dos dados
- [x] Conferência e consolidação dos dados
- [x] Divisão do litoral em trechos e métricas por trecho
- [x] Validação com registros de branqueamento de corais e sensibilidade à linha de base
- [x] Teste de tendência (Mann-Kendall com correção para autocorrelação)
- [x] Resposta da clorofila-a
- [ ] Atlas no GitHub Pages (em construção, pasta `atlas/`)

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
```

## Atlas

O atlas é um site do [Quarto](https://quarto.org) com gráficos interativos do Plotly. Ele lê
as tabelas de `outputs/tabelas/` e é gravado em `docs/`, publicado pelo GitHub Pages.

```
python -m pip install -e ".[atlas]"   # Plotly e Jupyter
quarto render atlas                   # gera o site em docs/
```

As mesmas funções podem ser usadas para outra região, passando outra caixa:

```python
from mhwceara import dados
from mhwceara.config import Caixa

dados.baixar_oisst(caixa=Caixa(lat_sul=-10, lat_norte=-6, lon_oeste=-36, lon_leste=-32),
                   anos=range(2000, 2021), regiao="pernambuco")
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
| Limite do Ceará (CE_UF_2025) | IBGE | IBGE, Malha Municipal 2025. |

## Licença

O código é distribuído sob a licença MIT (ver `LICENSE`). Os dados não fazem parte do
repositório e seguem os termos de uso de cada fonte.