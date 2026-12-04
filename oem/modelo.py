"""Modelo de valor justo OEM: dois componentes estimados com os dados, sem olhar o futuro.

Componente de ADOÇÃO (lei de potência no tempo), a âncora de longo prazo:
    log(Preço) = a + n · log(anos desde a gênese)

Componente ON-CHAIN (custo médio dos detentores), que acompanha o mercado:
    log(Preço) = a + b · log(Preço realizado) + c · log(anos desde a gênese)
    Preço realizado = preço médio pelo qual cada moeda se moveu pela última vez
    (Coin Metrics: preço ÷ MVRV).

Valor justo OEM = média geométrica dos dois, com o peso escolhido no painel:
    log(OEM) = peso · log(on-chain) + (1 − peso) · log(adoção)

Mais peso no on-chain deixa o valor justo mais correlacionado com o preço; mais peso
na adoção deixa o desconto mais útil para prever o retorno seguinte (nos testes de
2013 a 2026). Nenhum coeficiente é escolhido à mão: toda semana eles são estimados só
com as semanas anteriores, por regressão pela mediana (LAD), pouco sensível a bolhas.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from oem.config import MIN_SEMANAS_ESTIMACAO, PESO_ONCHAIN_PADRAO, ParametrosAtivo

COMPONENTES = ("Adocao", "Onchain")
QUANTIS_FAIXA = (0.10, 0.90)  # faixa de valor: 10% e 90% dos desvios passados frente à adoção


def _anos_desde(indice: pd.DatetimeIndex, data) -> np.ndarray:
    return ((indice - pd.Timestamp(data)) / pd.Timedelta(days=365.25)).to_numpy(dtype=float)


def regressores(base: pd.DataFrame, ativo: ParametrosAtivo) -> dict[str, pd.DataFrame]:
    """Variáveis explicativas de cada componente (sem o intercepto)."""
    tempo = np.log(np.maximum(0.1, _anos_desde(base.index, ativo.data_genesis)))
    adocao = pd.DataFrame({"Tempo": tempo}, index=base.index)
    onchain = pd.DataFrame({"Realizado": np.log(base["Realizado"].astype(float)), "Tempo": tempo}, index=base.index)
    return {"Adocao": adocao, "Onchain": onchain}


def _limites(ativo: ParametrosAtivo, componente: str, colunas) -> list[tuple[float, float]]:
    por_coluna = (
        {"Tempo": ativo.limites_adocao}
        if componente == "Adocao"
        else {"Realizado": ativo.limites_realizado, "Tempo": ativo.limites_tempo_onchain}
    )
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


def estimar_walk_forward(
    y: pd.Series, x: pd.DataFrame, limites, inicio=None, min_semanas: int = MIN_SEMANAS_ESTIMACAO
) -> pd.DataFrame:
    """Coeficientes em vigor em cada dia do índice de `y` (NaN antes da primeira estimativa).

    Os dados são agregados por semana (média de sábado a sexta). A estimativa feita
    com as semanas até a sexta-feira S vale a partir do sábado seguinte, então o
    coeficiente de um dia nunca usa aquele dia nem os seguintes.
    """
    nomes = ["Intercepto", *x.columns]
    dados = pd.concat([y.rename("y"), x], axis=1)
    if inicio is not None:
        dados = dados.loc[dados.index >= pd.Timestamp(inicio)]
    semanal = dados.resample("W-FRI").mean().dropna()
    if len(semanal) < min_semanas:
        return pd.DataFrame(np.nan, index=y.index, columns=nomes)

    matriz = np.column_stack([np.ones(len(semanal)), semanal[list(x.columns)].to_numpy()])
    alvo = semanal["y"].to_numpy()
    linhas, anterior = [], None
    for fim in range(min_semanas, len(semanal) + 1):
        a, b = matriz[:fim], alvo[:fim]
        anterior = regressao_lad(a, b, inicial=anterior)
        linhas.append(_respeitar_limites(anterior, a, b, limites))

    vigencia = semanal.index[min_semanas - 1 :] + pd.Timedelta(days=1)
    return pd.DataFrame(linhas, index=vigencia, columns=nomes).reindex(y.index, method="ffill")


def _faixa_sem_olhar_futuro(desvio_log: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Quantis 10% e 90% dos desvios semanais passados (até a semana anterior)."""
    semanal = desvio_log.resample("W-FRI").last().dropna()
    baixo = semanal.expanding(min_periods=52).quantile(QUANTIS_FAIXA[0])
    alto = semanal.expanding(min_periods=52).quantile(QUANTIS_FAIXA[1])

    def vigente(s: pd.Series) -> pd.Series:
        return pd.Series(s.to_numpy(), index=s.index + pd.Timedelta(days=1)).reindex(desvio_log.index, method="ffill")

    return vigente(baixo), vigente(alto)


def zscore_preco(preco: pd.Series, janela: int = 365, min_periodos: int = 30) -> pd.Series:
    """Distância do log do preço até a sua média de 365 dias, em desvios-padrão.
    Em log, uma alta de 50% pesa o mesmo em qualquer nível de preço.
    (Não é o MVRV: o MVRV usa o "realized cap" on-chain.)"""
    log_preco = np.log(preco)
    media = log_preco.rolling(window=janela, min_periods=min_periodos).mean()
    desvio = log_preco.rolling(window=janela, min_periods=min_periodos).std()
    z = (log_preco - media) / desvio.where(desvio > 1e-12)
    return z.fillna(0.0).rename("Z_Score")


def estimar_componentes(base: pd.DataFrame, ativo: ParametrosAtivo) -> pd.DataFrame:
    """Acrescenta à base os dois componentes do valor justo (USD), seus coeficientes
    (Coef_<componente>_<variável>), a faixa de valor da adoção, Mercado (BRL) e Z_Score."""
    df = base.copy()
    log_preco = np.log(df["Preco"].astype(float))
    for nome, x in regressores(df, ativo).items():
        coef = estimar_walk_forward(log_preco, x, _limites(ativo, nome, x.columns), inicio=ativo.inicio_estimacao)
        log_justo = coef["Intercepto"].to_numpy() + sum(coef[c].to_numpy() * x[c].to_numpy() for c in x.columns)
        df[f"Justo_{nome}_USD"] = np.exp(log_justo)
        for c in coef.columns:
            df[f"Coef_{nome}_{c}"] = coef[c]
    baixo, alto = _faixa_sem_olhar_futuro(log_preco - np.log(df["Justo_Adocao_USD"]))
    df["Adocao_Barato_USD"] = df["Justo_Adocao_USD"] * np.exp(baixo)
    df["Adocao_Caro_USD"] = df["Justo_Adocao_USD"] * np.exp(alto)
    df["MVRV_Atual"] = df["Preco"] / df["Realizado"]
    df["Mercado"] = df["Preco"] * df["BRL"]
    df["Z_Score"] = zscore_preco(df["Preco"])
    if "DXY" in df:
        df["1_DXY"] = 1 / df["DXY"]
    if "USD_CNY" in df:
        df["CNY_USD"] = 1 / df["USD_CNY"]
    return df


def aplicar_peso(df: pd.DataFrame, peso_onchain: float = PESO_ONCHAIN_PADRAO) -> pd.DataFrame:
    """Valor justo OEM (USD e BRL) = média geométrica ponderada dos dois componentes."""
    df = df.copy()
    peso = float(np.clip(peso_onchain, 0.0, 1.0))
    df["OEM_USD"] = np.exp(peso * np.log(df["Justo_Onchain_USD"]) + (1 - peso) * np.log(df["Justo_Adocao_USD"]))
    df["OEM"] = df["OEM_USD"] * df["BRL"]
    return df


def calcular_oem(base: pd.DataFrame, ativo: ParametrosAtivo, peso_onchain: float = PESO_ONCHAIN_PADRAO) -> pd.DataFrame:
    return aplicar_peso(estimar_componentes(base, ativo), peso_onchain)


def descrever_coeficientes(linha: pd.Series) -> str:
    """Os coeficientes em vigor, em palavras."""
    partes = [f"adoção ∝ tempo^{linha['Coef_Adocao_Tempo']:.2f}"]
    partes.append(
        f"on-chain ∝ preço realizado^{linha['Coef_Onchain_Realizado']:.2f} × tempo^{linha['Coef_Onchain_Tempo']:.2f}"
    )
    return " · ".join(partes)


def recortar_janela(df: pd.DataFrame, inicio) -> pd.DataFrame:
    """Recorta a janela exibida, descartando dias sem valor justo (modelo ainda
    sem histórico suficiente para ser estimado)."""
    return df.loc[df.index >= pd.Timestamp(inicio)].dropna(subset=["OEM"])
