"""Regra de decisão única da estratégia OEM e simulação histórica.

A mesma função `decidir_acao` é usada pelo painel live, pelo backtest e pelo
otimizador: o que é testado é exatamente o que roda ao vivo.

A regra trabalha com uma **exposição-alvo** (fração do patrimônio em cripto):

1. Tendência: com o preço acima da média de N dias, a exposição fica na metade
   de cima da faixa [mínima, máxima]; abaixo da média, na metade de baixo.
2. Valor justo: dentro dessa metade, o alvo sobe quando o preço está abaixo do
   valor justo e desce quando está acima (agressividade/2 × log(justo/preço)).
3. Saturação: com o Z-Score de preço no limite, o alvo vai para o piso da faixa.
4. Ritmo: a cada dia anda só uma fração (velocidade) do caminho até o alvo, e o
   momentum só freia: compra mais devagar em queda e vende mais devagar em alta.

Compra e venda são simétricas: a mesma distância até o alvo gera o mesmo tamanho
de ordem nos dois sentidos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Sequence

import numpy as np
import pandas as pd

SATURACAO = "SATURACAO"
COMPRA = "COMPRA"
VENDA = "VENDA"
MANTER = "MANTER"


@dataclass(frozen=True)
class Parametros:
    risco: float = 2.0  # agressividade: inclinação do alvo frente ao desconto (alvo += risco/2 × log(justo/preço))
    sensibilidade: float = 5.0  # força do freio de momentum (0 = sem freio)
    janela_momentum: int = 14  # dias usados no momentum
    z_limite: float = 4.0  # Z-Score de preço que leva o alvo ao piso da faixa
    exposicao_min: float = 0.0  # fração mínima do patrimônio em cripto
    exposicao_max: float = 1.0  # fração máxima do patrimônio em cripto
    media_tendencia: int = 200  # dias da média móvel do filtro de tendência (0 = sem filtro)
    velocidade: float = 0.10  # fração da distância até o alvo percorrida por dia
    ordem_minima: float = 30.0  # ordens menores que isso (R$) não são enviadas


class Decisao(NamedTuple):
    regime: str
    frac_compra: float = 0.0  # fração do caixa a comprar
    frac_venda: float = 0.0  # fração do saldo cripto a vender
    alvo: float = 0.0  # exposição-alvo
    exposicao: float = 0.0  # exposição atual
    valor_desejado: float = 0.0  # R$ que a regra quis negociar hoje (+ compra, − venda), antes da ordem mínima


def _limitar(valor: float, minimo: float, maximo: float) -> float:
    return minimo if valor < minimo else maximo if valor > maximo else valor


def calcular_delta(valor_justo: float, preco: float) -> float:
    """Desconto (+) ou prêmio (-) do preço frente ao valor justo."""
    return (valor_justo - preco) / valor_justo


def faixa_exposicao(preco: float, media: float, p: Parametros) -> tuple[float, float]:
    """Metade de cima da faixa com o preço acima da média de tendência; metade de baixo abaixo dela."""
    if p.media_tendencia <= 0 or media is None or not math.isfinite(media):
        return p.exposicao_min, p.exposicao_max
    meio = (p.exposicao_min + p.exposicao_max) / 2
    return (meio, p.exposicao_max) if preco >= media else (p.exposicao_min, meio)


def exposicao_alvo(valor_justo: float, preco: float, media: float, z_score: float, p: Parametros) -> tuple[float, bool]:
    """(alvo, saturado)."""
    piso, teto = faixa_exposicao(preco, media, p)
    if z_score >= p.z_limite:
        return piso, True
    centro = (piso + teto) / 2
    return _limitar(centro + (p.risco / 2) * math.log(valor_justo / preco), piso, teto), False


def decidir_acao(
    valor_justo: float,
    preco: float,
    media: float,
    momentum: float,
    z_score: float,
    caixa: float,
    saldo_cripto: float,
    p: Parametros,
) -> Decisao:
    total = caixa + saldo_cripto * preco
    alvo, saturado = exposicao_alvo(valor_justo, preco, media, z_score, p)
    if total <= 0:
        return Decisao(MANTER, alvo=alvo)
    atual = saldo_cripto * preco / total
    distancia = alvo - atual
    if saturado and distancia > 0:  # preço esticado: nunca compra
        return Decisao(SATURACAO, alvo=alvo, exposicao=atual)
    if distancia > 0:  # compra: freia se o preço vem caindo
        freio = _limitar(1 + momentum * p.sensibilidade, 0.0, 1.0)
    else:  # venda: freia se o preço vem subindo
        freio = _limitar(1 - momentum * p.sensibilidade, 0.0, 1.0)
    valor = p.velocidade * freio * distancia * total

    if valor >= p.ordem_minima and caixa >= p.ordem_minima:
        return Decisao(COMPRA, frac_compra=min(valor, caixa) / caixa, alvo=alvo, exposicao=atual, valor_desejado=valor)
    if valor <= -p.ordem_minima and saldo_cripto > 0:
        frac = min(-valor / preco, saldo_cripto) / saldo_cripto
        return Decisao(SATURACAO if saturado else VENDA, frac_venda=frac, alvo=alvo, exposicao=atual, valor_desejado=valor)
    return Decisao(SATURACAO if saturado else MANTER, alvo=alvo, exposicao=atual, valor_desejado=valor)


def calcular_momentum(precos: pd.Series, janela: int) -> np.ndarray:
    """Variação percentual em `janela` dias (só usa o passado)."""
    return pd.Series(precos).pct_change(periods=janela).fillna(0.0).to_numpy(dtype=float)


def calcular_media(precos: pd.Series, dias: int) -> np.ndarray:
    """Média móvel de `dias` dias (NaN até haver dias suficientes; 0 = sem filtro)."""
    if dias <= 0:
        return np.full(len(precos), np.nan)
    return pd.Series(precos).rolling(window=dias, min_periods=dias).mean().to_numpy(dtype=float)


def indicadores(historico: pd.Series, indice, janela: int, media: int) -> tuple[np.ndarray, np.ndarray]:
    """Momentum e média de tendência calculados sobre todo o histórico de preços (para
    que o começo de uma janela já tenha a média de 200 dias) e alinhados ao `indice`."""
    h = pd.Series(historico)
    mom = pd.Series(calcular_momentum(h, janela), index=h.index).reindex(indice).fillna(0.0).to_numpy()
    med = pd.Series(calcular_media(h, media), index=h.index).reindex(indice).to_numpy()
    return mom, med


def chaves_mes(datas: pd.DatetimeIndex | pd.Series) -> np.ndarray:
    datas = pd.DatetimeIndex(datas)
    return (datas.year * 12 + datas.month).to_numpy()


@dataclass
class ResultadoSimulacao:
    patrimonio: np.ndarray
    fluxos: np.ndarray  # aportes externos de cada dia (já incluídos no patrimônio)
    caixa: np.ndarray
    valor_cripto: np.ndarray
    caixa_final: float
    cripto_final: float
    total_investido: float


def simular_estrategia(
    precos: Sequence[float],
    valores_justos: Sequence[float],
    z_scores: Sequence[float],
    momentum: Sequence[float],
    medias: Sequence[float],
    meses: Sequence[int],
    p: Parametros,
    capital_inicial: float,
    cripto_inicial: float,
    aporte_mensal: float,
    taxa: float,
) -> ResultadoSimulacao:
    """`momentum` e `medias` vêm calculados sobre a série inteira (só olham o passado),
    para que um trecho simulado use o mesmo histórico que teria ao vivo.

    A decisão de um dia usa o fechamento daquele dia; a ordem é executada no
    fechamento do dia seguinte (não dá para decidir e operar no mesmo fechamento)."""
    precos = np.asarray(precos, dtype=float).tolist()
    justos = np.asarray(valores_justos, dtype=float).tolist()
    zs = np.asarray(z_scores, dtype=float).tolist()
    moms = np.asarray(momentum, dtype=float).tolist()
    meds = np.asarray(medias, dtype=float).tolist()
    meses = np.asarray(meses).tolist()
    n = len(precos)

    caixa, cripto = float(capital_inicial), float(cripto_inicial)
    total_investido = capital_inicial + cripto_inicial * precos[0]
    mes_anterior = meses[0]
    patrimonio, fluxos, hist_caixa, hist_cripto = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n

    pendente: Decisao | None = None
    for i in range(n):
        preco = precos[i]
        if meses[i] != mes_anterior:
            caixa += aporte_mensal
            total_investido += aporte_mensal
            fluxos[i] = aporte_mensal
            mes_anterior = meses[i]

        # Executa hoje a ordem decidida ontem.
        if pendente is not None and pendente.frac_venda > 0:
            quantidade = cripto * pendente.frac_venda
            caixa += quantidade * preco * (1 - taxa)
            cripto -= quantidade
        elif pendente is not None and pendente.frac_compra > 0:
            valor = caixa * pendente.frac_compra
            cripto += valor * (1 - taxa) / preco
            caixa -= valor
        pendente = decidir_acao(justos[i], preco, meds[i], moms[i], zs[i], caixa, cripto, p)

        hist_caixa[i] = caixa
        hist_cripto[i] = cripto * preco
        patrimonio[i] = caixa + cripto * preco

    return ResultadoSimulacao(
        patrimonio=np.array(patrimonio),
        fluxos=np.array(fluxos),
        caixa=np.array(hist_caixa),
        valor_cripto=np.array(hist_cripto),
        caixa_final=caixa,
        cripto_final=cripto,
        total_investido=total_investido,
    )


def simular_dca(
    precos: Sequence[float],
    meses: Sequence[int],
    capital_inicial: float,
    cripto_inicial: float,
    aporte_mensal: float,
    taxa: float,
) -> ResultadoSimulacao:
    """Benchmark: compra tudo no início e todo aporte mensal no dia em que entra."""
    precos = np.asarray(precos, dtype=float)
    meses = np.asarray(meses)
    n = len(precos)
    fluxos = np.zeros(n)
    novos_meses = np.r_[False, meses[1:] != meses[:-1]]
    fluxos[novos_meses] = aporte_mensal

    compras = fluxos * (1 - taxa) / precos
    compras[0] += capital_inicial * (1 - taxa) / precos[0]
    quantidade = cripto_inicial + np.cumsum(compras)
    patrimonio = quantidade * precos
    total_investido = capital_inicial + cripto_inicial * precos[0] + fluxos.sum()
    return ResultadoSimulacao(
        patrimonio=patrimonio,
        fluxos=fluxos,
        caixa=np.zeros(n),
        valor_cripto=patrimonio,
        caixa_final=0.0,
        cripto_final=float(quantidade[-1]),
        total_investido=float(total_investido),
    )
