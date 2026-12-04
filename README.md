# Terminal Quantitativo OEM

Painel em Streamlit que estima um **valor justo** para Bitcoin e Ethereum a partir de
variáveis macro (liquidez M2, juro real, DXY) e de uma curva de adoção, e transforma a
distância entre preço e valor justo em sinais de compra e venda.

> ⚠️ Ferramenta de estudo. Backtests e projeções usam dados passados e não garantem
> resultados futuros. Nada aqui é recomendação de investimento.

## Como rodar

```bash
pip install -r requirements.txt
streamlit run app_oem.py
```

O app lê os segredos do Streamlit (`.streamlit/secrets.toml` localmente, ou o painel
*Secrets* no Streamlit Cloud). Ele precisa de `FRED_API_KEY` (chave gratuita em
<https://fred.stlouisfed.org/docs/api/api_key.html>) e dos usuários do login:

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

Opções: `--ativo BTC|ETH`, `--semanal` (só sextas-feiras). A tabela traz os coeficientes em vigor em cada dia (`Coef_*`).

## Estrutura

| Arquivo | O que faz |
|---|---|
| `app_oem.py` | Login, barra lateral e carregamento; chama as telas |
| `oem/config.py` | Parâmetros por ativo e defasagens de publicação |
| `oem/dados.py` | Busca e alinhamento das fontes (Binance, FRED, Yahoo, Blockchain.com) |
| `oem/carregamento.py` | Cache do Streamlit em volta das fontes e do modelo |
| `oem/modelo.py` | Valor justo com coeficientes estimados sem olhar o futuro, Z-Score |
| `oem/estrategia.py` | **Regra de decisão única** + simulação do backtest |
| `oem/metricas.py` | Retorno TWR, Sharpe, Sortino, drawdown, correlações |
| `oem/otimizador.py` | Otimização walk-forward (treino × teste) |
| `oem/previsao.py` | Projeção com rede neural avaliada sem olhar o futuro |
| `oem/telas.py` | As quatro abas do painel |
| `motor_oem.py` | Versão de linha de comando |
| `tests/` | Testes automatizados (`pytest`) |

## O modelo

```
log(Preço / Liquidez) = c0 + c_adoção · log(anos desde a gênese) + c_juro · juro real (p.p.)
Liquidez = M2 dos EUA × (100 / DXY)
```

- **Preço em unidades de liquidez.** O preço é dividido pelo M2 corrigido pela força do
  dólar. Isso é a unidade de medida do modelo, não um coeficiente estimado.
- **Adoção como lei de potência no tempo**, contada desde a gênese de cada ativo (BTC:
  03/01/2009; ETH: 30/07/2015).
- **Juro real com efeito exponencial.** +1 p.p. de juro real multiplica o valor justo por
  `exp(c_juro)`. Não há polo: o modelo antigo usava `1/(juro + 0,5)`, que explodia perto
  de −0,5% e ficava travado em 10× com juro real negativo (2020–21).
- **Nenhum coeficiente é escolhido à mão.** Toda semana, `c0`, `c_adoção` e `c_juro` são
  estimados só com as semanas anteriores, por regressão pela mediana (LAD), pouco sensível
  a bolhas e crashes. A primeira estimativa exige 2 anos de dados. Os coeficientes ficam
  dentro de limites razoáveis (`oem/config.py`): o juro real nunca pode *aumentar* o valor
  justo, e +1 p.p. tira no máximo ~45% dele.
- **Dificuldade de mineração desligada por padrão.** Ela acompanha o próprio preço
  (mineradores ligam máquinas quando dá lucro) e cresce com a eficiência dos ASICs, o que
  tornava o valor justo circular. Pode ser religada com `usa_dificuldade=True` em
  `oem/config.py`; aí o modelo estima a elasticidade dela.
- **Saíram** o ALPHA fixo (3,4), um número que não vinha de uma estimação sem olhar o
  futuro; o ciclo de halving em cosseno, cuja fase era imposta (máximo no dia do halving,
  enquanto os topos históricos vieram 12–18 meses depois); o prêmio de escassez linear
  desde 2020; a curva logística de adoção com centro escolhido à mão (no ETH ela impunha
  ~15% de alta por ano em 2026); e o multiplicador "M2 global" (×4,8), que não mudava nada.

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
- **Rede neural.** Prevê o retorno (não o preço), é re-treinada ao longo do tempo,
  escolhe memória/horizonte num período de validação e reporta o resultado num
  período de teste posterior, sempre comparando com referências ingênuas.

## Testes

```bash
pip install -r requirements-dev.txt
pytest
```

Os testes não acessam a internet: usam dados sintéticos e rodam o app inteiro com o
`AppTest` do Streamlit.
