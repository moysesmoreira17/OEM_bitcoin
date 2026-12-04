"""Modelo de valor justo OEM (estimado com os dados, sem olhar o futuro).

    log(Preço / Liquidez) = c0 + c_adoção · log(anos desde a gênese)
                               + c_juro · juro real (p.p.)
                               [+ c_dif · log(dificuldade), se ligada]
                               [+ c_ndx · log(Nasdaq 100), se ligada]

    Liquidez = M2 × (100 / DXY)

O preço é medido em "unidades de liquidez" (M2 corrigido pela força do dólar).
Sobre isso, a adoção entra como lei de potência no tempo e o juro real como
efeito exponencial (sem polo: o valor justo não explode quando o juro real fica
negativo).

Nenhum coeficiente é escolhido à mão: a cada semana eles são estimados só com as
semanas anteriores (walk-forward), por regressão pela mediana (LAD), que é pouco
sensível a bolhas e crashes. O valor justo de um dia usa os coeficientes da
semana anterior e os dados já publicados naquele dia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from oem.config import MIN_SEMANAS_ESTIMACAO, ParametrosAtivo

PISO_DXY = 50.0


def _anos_desde(indice: pd.DatetimeIndex, data) -> np.ndarray:
    return ((indice - pd.Timestamp(data)) / pd.Timedelta(days=365.25)).to_numpy(dtype=float)


def liquidez_usd(base: pd.DataFrame) -> pd.Series:
    """M2 dos EUA corrigido pela força do dólar (100 / DXY)."""
    return (base["M2"] * 100.0 / np.maximum(PISO_DXY, base["DXY"])).rename("Liquidez")


def regressores(base: pd.DataFrame, ativo: ParametrosAtivo) -> pd.DataFrame:
    """Variáveis explicativas do modelo, uma coluna por coeficiente (sem o intercepto)."""
    x = pd.DataFrame(index=base.index)
    x["Adocao"] = np.log(np.maximum(0.1, _anos_desde(base.index, ativo.data_genesis)))
    x["Juro"] = base["Juro"].astype(float)
    if ativo.usa_dificuldade:
        x["Dificuldade"] = np.log(base["Diff"].astype(float))
    if ativo.usa_nasdaq:
        x["Nasdaq"] = np.log(base["NDX"].astype(float))
    return x


def _limites(ativo: ParametrosAtivo, colunas) -> list[tuple[float, float]]:
    por_coluna = {
        "Adocao": ativo.limites_adocao,
        "Juro": ativo.limites_juro,
        "Dificuldade": ativo.limites_dificuldade,
        "Nasdaq": ativo.limites_nasdaq,
    }
    return [por_coluna[c] for c in colunas]


def regressao_lad(x: np.ndarray, y: np.ndarray, inicial: np.ndarray | None = None, iteracoes: int = 200) -> np.ndarray:
    """Regressão pela mediana (menor soma dos erros absolutos), por mínimos
    quadrados reponderados. `x` já inclui a coluna de 1s do intercepto."""
    beta = np.linalg.lstsq(x, y, rcond=None)[0] if inicial is None else np.asarray(inicial, dtype=float)
    for _ in range(iteracoes):
        peso = np.sqrt(1.0 / np.maximum(np.abs(y - x @ beta), 1e-6))
        novo = np.linalg.lstsq(x * peso[:, None], y * peso, rcond=None)[0]
        if np.max(np.abs(novo - beta)) < 1e-9:
            return novo
        beta = novo
    return beta


def _respeitar_limites(beta: np.ndarray, x: np.ndarray, y: np.ndarray, limites) -> np.ndarray:
    """Se algum coeficiente sair do intervalo aceitável, ele fica no limite e o
    intercepto é refeito (mediana do que sobra), para o modelo continuar centrado."""
    inclinacoes = beta[1:]
    presas = np.clip(inclinacoes, [l[0] for l in limites], [l[1] for l in limites])
    if np.array_equal(presas, inclinacoes):
        return beta
    return np.concatenate([[np.median(y - x[:, 1:] @ presas)], presas])


def estimar_coeficientes(base: pd.DataFrame, ativo: ParametrosAtivo, min_semanas: int = MIN_SEMANAS_ESTIMACAO) -> pd.DataFrame:
    """Coeficientes em vigor em cada dia da base (NaN antes da primeira estimativa).

    Os dados são agregados por semana (média de sábado a sexta). A estimativa feita
    com as semanas até a sexta-feira S vale a partir do sábado seguinte, então o
    coeficiente de um dia nunca usa aquele dia nem os seguintes.
    """
    x = regressores(base, ativo)
    y = (np.log(base["Preco"]) - np.log(liquidez_usd(base))).rename("y")
    semanal = pd.concat([y, x], axis=1).resample("W-FRI").mean().dropna()
    nomes = ["Intercepto", *x.columns]
    if len(semanal) < min_semanas:
        return pd.DataFrame(np.nan, index=base.index, columns=nomes)

    matriz = np.column_stack([np.ones(len(semanal)), semanal[list(x.columns)].to_numpy()])
    alvo = semanal["y"].to_numpy()
    limites = _limites(ativo, x.columns)

    linhas, anterior = [], None
    for fim in range(min_semanas, len(semanal) + 1):
        a, b = matriz[:fim], alvo[:fim]
        anterior = regressao_lad(a, b, inicial=anterior)
        linhas.append(_respeitar_limites(anterior, a, b, limites))

    vigencia = semanal.index[min_semanas - 1 :] + pd.Timedelta(days=1)
    coeficientes = pd.DataFrame(linhas, index=vigencia, columns=nomes)
    return coeficientes.reindex(base.index, method="ffill")


def zscore_preco(preco: pd.Series, janela: int = 365, min_periodos: int = 30) -> pd.Series:
    """Distância do log do preço até a sua média de 365 dias, em desvios-padrão.
    Em log, uma alta de 50% pesa o mesmo em qualquer nível de preço.
    (Não é o MVRV: o MVRV usa o "realized cap" on-chain.)"""
    log_preco = np.log(preco)
    media = log_preco.rolling(window=janela, min_periods=min_periodos).mean()
    desvio = log_preco.rolling(window=janela, min_periods=min_periodos).std()
    z = (log_preco - media) / desvio.where(desvio > 1e-12)
    return z.fillna(0.0).rename("Z_Score")


def calcular_oem(base: pd.DataFrame, ativo: ParametrosAtivo) -> pd.DataFrame:
    """Acrescenta à base: coeficientes (Coef_*), OEM_USD, OEM (BRL), Mercado (BRL) e Z_Score."""
    df = base.copy()
    coeficientes = estimar_coeficientes(df, ativo)
    x = regressores(df, ativo)
    log_justo = coeficientes["Intercepto"].to_numpy() + sum(
        coeficientes[c].to_numpy() * x[c].to_numpy() for c in x.columns
    )
    for nome in coeficientes.columns:
        df[f"Coef_{nome}"] = coeficientes[nome]
    df["OEM_USD"] = np.exp(log_justo) * liquidez_usd(df)
    df["Mercado"] = df["Preco"] * df["BRL"]
    df["OEM"] = df["OEM_USD"] * df["BRL"]
    df["Z_Score"] = zscore_preco(df["Preco"])
    df["1_DXY"] = 1 / df["DXY"]
    if "USD_CNY" in df:
        df["CNY_USD"] = 1 / df["USD_CNY"]
    return df


def descrever_coeficientes(linha: pd.Series) -> str:
    """Os coeficientes em vigor, em palavras."""
    partes = [f"adoção ∝ tempo^{linha['Coef_Adocao']:.2f}"]
    partes.append(f"juro real: {np.expm1(linha['Coef_Juro']) * 100:+.0f}% no valor justo por +1 p.p.")
    if "Coef_Dificuldade" in linha:
        partes.append(f"elasticidade à dificuldade: {linha['Coef_Dificuldade']:.2f}")
    if "Coef_Nasdaq" in linha:
        partes.append(f"elasticidade ao Nasdaq: {linha['Coef_Nasdaq']:.2f}")
    return " · ".join(partes)


def recortar_janela(df: pd.DataFrame, inicio) -> pd.DataFrame:
    """Recorta a janela exibida, descartando dias sem valor justo (modelo ainda
    sem histórico suficiente para ser estimado)."""
    return df.loc[df.index >= pd.Timestamp(inicio)].dropna(subset=["OEM"])


def oem_com_dxy_atual(oem_usd: float, dxy_historico: float, dxy_atual: float) -> float:
    """Reaplica o fator DXY com a cotação ao vivo (o valor justo é proporcional a 100/DXY)."""
    return oem_usd * (max(PISO_DXY, dxy_historico) / max(PISO_DXY, dxy_atual))
