# Terminal Quantitativo OEM

Painel em Streamlit que estima um **valor justo** para Bitcoin e Ethereum a partir de
dois componentes estimados com os dados (on-chain e adoção), mostra o histórico de até
16 anos e transforma a distância entre preço e valor justo em uma exposição-alvo.

> ⚠️ Ferramenta de estudo. Backtests e projeções usam dados passados e não garantem
> resultados futuros. Nada aqui é recomendação de investimento.

## Como rodar

```bash
pip install -r requirements.txt
streamlit run app_oem.py
```

O app lê os segredos do Streamlit (`.streamlit/secrets.toml` localmente, ou o painel
*Secrets* no Streamlit Cloud): os usuários do login e, opcionalmente, `FRED_API_KEY`
(chave gratuita em <https://fred.stlouisfed.org/docs/api/api_key.html>), que só alimenta
o radar de fatores (M2 e juro real):

```toml
FRED_API_KEY = "sua_chave"

[usuarios]
admin = "uma senha forte"
```

O formato antigo (`admin = "senha"` direto na raiz) ainda funciona, mas a chave da FRED
nunca é aceita como usuário. **Nunca versione `secrets.toml`** (o `.gitignore` bloqueia
esse nome em qualquer pasta).

### Linha de comando

Gera a tabela histórica sem abrir o app (mesmo código do painel):

```bash
FRED_API_KEY=sua_chave python motor_oem.py --meses 48 --saida Historico_OEM.xlsx --grafico oem.html
```

Opções: `--ativo BTC|ETH`, `--semanal` (só sextas-feiras), `--peso-onchain 0-100`. A tabela traz os dois componentes, o preço realizado, os coeficientes em vigor (`Coef_*`) e a exposição-alvo.

## Estrutura

| Arquivo | O que faz |
|---|---|
| `app_oem.py` | Login, barra lateral e carregamento; chama as telas |
| `oem/config.py` | Parâmetros por ativo e defasagens de publicação |
| `oem/dados.py` | Busca e alinhamento das fontes (Binance, Coin Metrics, DefiLlama, FRED, Yahoo) |
| `oem/carregamento.py` | Cache do Streamlit em volta das fontes e do modelo |
| `oem/modelo.py` | Componentes on-chain e de adoção estimados sem olhar o futuro, faixa de valor, Z-Score |
| `oem/estrategia.py` | **Regra de decisão única** + simulação do backtest |
| `oem/metricas.py` | Retorno TWR, Sharpe, Sortino, drawdown, correlações |
| `oem/otimizador.py` | Otimização walk-forward (treino × teste) |
| `oem/telas.py` | As três abas do painel (monitoramento, backtest, otimizador) |
| `motor_oem.py` | Versão de linha de comando |
| `tests/` | Testes automatizados (`pytest`) |

## O modelo

```
Adoção (âncora lenta):       log(Preço) = a + n · log(anos desde a gênese)
On-chain (segue o mercado):  log(Preço) = a + b · log(Preço realizado) + c · log(anos desde a gênese)
Valor justo OEM:             log(OEM)   = peso · log(on-chain) + (1 − peso) · log(adoção)
```

- **Preço realizado** é o custo médio on-chain: cada moeda vale o preço do dia em que se
  moveu pela última vez. Vem da Coin Metrics (API gratuita): preço ÷ MVRV.
- **Adoção** é uma lei de potência no tempo, contada desde a gênese (BTC: 03/01/2009;
  ETH: 30/07/2015). A **faixa de valor** mostra os percentis 10% e 90% dos desvios
  passados frente a ela.
- **Peso** (barra lateral, padrão 50%): mais on-chain deixa o valor justo mais colado ao
  preço; mais adoção deixa o desconto mais útil como sinal.
- **Nenhum coeficiente é escolhido à mão.** Toda semana eles são estimados só com as
  semanas anteriores, por regressão pela mediana (LAD), a partir de 2011 (BTC) ou 2016
  (ETH). A primeira estimativa exige 2 anos de dados, então o valor justo do BTC começa
  no fim de 2012.
- **Histórico longo.** Antes de a Binance listar o par (2017), o preço diário vem da
  Coin Metrics. A janela vai até 16 anos e o painel tem uma visão de todo o histórico.
- **Macro e liquidez** (Nasdaq, DXY, M2, juro real, stablecoins) ficam no radar de
  fatores, sem entrar na fórmula: nos testes, somados ao preço realizado, eles pioraram a
  correlação fora da amostra.

### O que os testes mostraram (semanal, fora da amostra)

Correlação dos retornos com o preço do BTC, de 2013 a 2026, por peso do on-chain:

| Peso on-chain | 1 semana | 3 meses | 1 ano | 4 anos | Desconto prevê 1 ano |
|---|---|---|---|---|---|
| 0% (só adoção) | 0,15 | 0,24 | 0,08 | 0,66 | +0,38 |
| 50% (padrão) | 0,39 | 0,61 | 0,57 | 0,87 | +0,27 |
| 100% (só on-chain) | 0,42 | 0,71 | 0,78 | 0,93 | +0,01 |

O modelo anterior (macro + tempo) tinha correlação semanal de 0,17 de 2021 a 2026. No
backtest diário de 08/2019 a 12/2026 em dólar, com a regra de exposição-alvo: Sharpe
0,70 com o peso padrão, 0,75 só com adoção, 0,67 só com on-chain, 0,65 com o modelo
anterior e 0,66 no DCA.

## Regra de compra e venda (exposição-alvo)

A regra decide quanto do patrimônio (caixa + cripto) deve estar em cripto e anda até
esse alvo aos poucos. Compra e venda são simétricas.

1. **Tendência.** Com o preço acima da média de 200 dias, o alvo fica na metade de cima
   da faixa de exposição (por padrão, 50–100%); abaixo dela, na metade de baixo (0–50%).
   Média 0 desliga o filtro.
2. **Valor justo.** Dentro dessa metade, o alvo parte do centro e anda
   `agressividade/2 × log(justo/preço)`: sobe com desconto, desce com prêmio.
   Agressividade 0 ignora o valor justo.
3. **Saturação.** Com o Z-Score de preço no limite, o alvo vai ao piso da faixa e a
   regra não compra.
4. **Ritmo.** Cada dia cobre só uma fração (velocidade, padrão 10%) da distância até o
   alvo. O momentum só freia: compra mais devagar quando o preço vem caindo e vende
   mais devagar quando vem subindo. Ordens abaixo de R$ 30 não são enviadas.

Ela substitui a regra antiga (até 90% do caixa por dia na compra e 10% do saldo na
venda, com o momentum *acelerando* compras em queda), que no backtest de 08/2019 a
12/2026 teve Sharpe 0,30 contra 0,82 da regra nova (com o valor justo da época).

## Correlação com o preço

O painel mostra a correlação semanal do preço com o valor justo, o Nasdaq, o dólar
(1/DXY) e o yuan, e a correlação dos retornos com o valor justo e com cada componente em
1 semana, 1 mês, 3 meses, 1 ano, 2 anos e 4 anos. Correlação semanal perto
de 1 só viria de um valor justo que copiasse o preço; aí o desconto deixaria de dizer
alguma coisa. O peso do on-chain controla essa troca.

## Escolhas de metodologia

- **Uma regra só.** O painel live, o backtest e o otimizador chamam a mesma função
  `decidir_acao`, então o que é testado é exatamente o que roda ao vivo.
- **Sem dados do futuro no backtest.** O M2 entra com 49 dias de defasagem e o juro
  real com 1 dia, que é quando esses dados ficam públicos (ajustável em `oem/config.py`).
  Os coeficientes do valor justo de um dia vêm só das semanas anteriores.
- **Aportes não são lucro.** Sharpe, Sortino e drawdown usam o retorno ponderado no
  tempo (TWR), que desconta o dinheiro novo de cada mês.
- **Otimizador walk-forward.** Os parâmetros são escolhidos no início da janela
  (treino) e medidos no final (teste), que o otimizador não viu.
- **Sem valores inventados.** Se uma fonte obrigatória falhar, o painel avisa e não
  calcula nada. Fontes opcionais (Nasdaq, Yuan) só tiram o gráfico ou a correlação.
- **Z-Score de preço.** É a distância do *log* do preço até a sua média de 365 dias, em
  desvios-padrão (em log, uma alta de 50% pesa o mesmo em qualquer nível de preço). Não é
  o MVRV on-chain.
- **Correlações** são calculadas sobre retornos semanais, não sobre níveis de preço.
- **Backtest sem operar no mesmo fechamento.** A ordem decidida com o fechamento de um
  dia é executada no fechamento do dia seguinte.
- **Sem rede neural.** A aba de projeção (MLP) saiu: com os dados reais de 2022 a 2026,
  o erro dela foi 10% a 26% maior do que supor que o preço não muda.

## Testes

```bash
pip install -r requirements-dev.txt
pytest
```

Os testes não acessam a internet: usam dados sintéticos e rodam o app inteiro com o
`AppTest` do Streamlit.
