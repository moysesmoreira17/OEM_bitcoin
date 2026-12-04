import math

import numpy as np
import pandas as pd
import pytest

from oem import modelo
from oem.config import ATIVOS, MIN_SEMANAS_ESTIMACAO

BTC = ATIVOS["Bitcoin (BTC)"]
ETH = ATIVOS["Ethereum (ETH)"]


def _base_conhecida(base, n=4.0, b=0.8, c=0.5, ruido=0.0, semente=3):
    """Preço gerado pela forma do componente on-chain, com coeficientes conhecidos.
    O preço realizado é independente do tempo (passeio aleatório próprio)."""
    rng = np.random.default_rng(semente)
    x = modelo.regressores(base, BTC)
    alterada = base.copy()
    alterada["Realizado"] = 20_000 * np.exp(np.cumsum(rng.normal(0, 0.01, len(base))))
    tempo = x["Adocao"]["Tempo"]
    alterada["Preco"] = np.exp(-3.0 + b * np.log(alterada["Realizado"]) + c * tempo + ruido * rng.standard_normal(len(base)))
    return alterada


def test_on_chain_recupera_coeficientes_conhecidos(base):
    df = modelo.estimar_componentes(_base_conhecida(base), BTC)
    ultimo = df.iloc[-1]
    assert math.isclose(ultimo["Coef_Onchain_Realizado"], 0.8, abs_tol=0.05)
    assert math.isclose(ultimo["Coef_Onchain_Tempo"], 0.5, abs_tol=0.3)
    validos = df.dropna(subset=["Justo_Onchain_USD"])
    assert np.allclose(validos["Justo_Onchain_USD"], validos["Preco"], rtol=0.02)  # sem ruído: justo = preço


def test_adocao_recupera_lei_de_potencia(base):
    alterada = base.copy()
    tempo = modelo.regressores(base, BTC)["Adocao"]["Tempo"]
    alterada["Preco"] = np.exp(-10.0 + 5.8 * tempo)
    df = modelo.estimar_componentes(alterada, BTC)
    assert math.isclose(df["Coef_Adocao_Tempo"].iloc[-1], 5.8, abs_tol=0.05)


def test_lad_resiste_a_bolha():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(300), np.linspace(0, 3, 300)])
    y = 1.0 + 2.0 * x[:, 1] + 0.01 * rng.standard_normal(300)
    y[200:230] += 2.0  # 10% dos pontos numa "bolha"
    beta = modelo.regressao_lad(x, y)
    assert np.allclose(beta, [1.0, 2.0], atol=0.02)


def test_coeficientes_respeitam_limites(base):
    # Preço caindo enquanto o custo médio sobe: elasticidade negativa não é aceita (fica em 0).
    df = modelo.estimar_componentes(_base_conhecida(base, b=-0.6), BTC)
    coef = df["Coef_Onchain_Realizado"].dropna()
    assert (coef >= BTC.limites_realizado[0] - 1e-12).all() and (coef <= BTC.limites_realizado[1] + 1e-12).all()
    assert np.isclose(coef.iloc[-1], 0.0)


def test_valor_justo_nao_olha_o_futuro(base):
    corte = base.index[900]
    alterada = base.copy()
    alterada.loc[alterada.index > corte, "Preco"] *= 5  # muda só o futuro
    a = modelo.calcular_oem(base, BTC)
    b = modelo.calcular_oem(alterada, BTC)
    ate_corte = a.index <= corte
    colunas = ["OEM_USD", "Justo_Onchain_USD", "Justo_Adocao_USD", "Adocao_Barato_USD", "Adocao_Caro_USD"]
    pd.testing.assert_frame_equal(a.loc[ate_corte, colunas], b.loc[ate_corte, colunas])
    assert not np.allclose(a["OEM_USD"].iloc[-1], b["OEM_USD"].iloc[-1])


def test_sem_estimativa_antes_do_minimo_de_semanas(base):
    df = modelo.calcular_oem(base, BTC)
    primeiro_valido = df["OEM"].first_valid_index()
    semanas = (primeiro_valido - df.index[0]).days / 7
    assert MIN_SEMANAS_ESTIMACAO - 1 <= semanas <= MIN_SEMANAS_ESTIMACAO + 1
    janela = modelo.recortar_janela(df, base.index[0])
    assert janela["OEM"].notna().all() and janela.index[0] == primeiro_valido


def test_inicio_da_estimacao_descarta_o_comeco(base):
    from dataclasses import replace

    tarde = replace(BTC, inicio_estimacao=base.index[300].to_pydatetime())
    df = modelo.calcular_oem(base, tarde)
    semanas = (df["OEM"].first_valid_index() - base.index[300]).days / 7
    assert MIN_SEMANAS_ESTIMACAO - 1 <= semanas <= MIN_SEMANAS_ESTIMACAO + 1


@pytest.mark.parametrize("peso", [0.0, 0.3, 1.0])
def test_peso_e_media_geometrica_dos_componentes(base, peso):
    comp = modelo.estimar_componentes(base, BTC)
    df = modelo.aplicar_peso(comp, peso).dropna(subset=["OEM_USD"])
    esperado = df["Justo_Onchain_USD"] ** peso * df["Justo_Adocao_USD"] ** (1 - peso)
    np.testing.assert_allclose(df["OEM_USD"], esperado, rtol=1e-12)
    np.testing.assert_allclose(df["OEM"], df["OEM_USD"] * df["BRL"], rtol=1e-12)


def test_faixa_da_adocao_envolve_o_valor_de_adocao(base):
    df = modelo.estimar_componentes(base, BTC).dropna(subset=["Adocao_Barato_USD", "Adocao_Caro_USD"])
    assert len(df) > 0
    assert (df["Adocao_Barato_USD"] <= df["Adocao_Caro_USD"]).all()


def test_eth_conta_adocao_desde_o_proprio_lancamento(base):
    x_btc, x_eth = modelo.regressores(base, BTC)["Adocao"], modelo.regressores(base, ETH)["Adocao"]
    assert (x_eth["Tempo"] < x_btc["Tempo"]).all()


def test_zscore_preco_constante_e_zero():
    preco = pd.Series(100.0, index=pd.date_range("2024-01-01", periods=400))
    assert (modelo.zscore_preco(preco) == 0).all()


def test_zscore_em_log_nao_depende_da_escala():
    rng = np.random.default_rng(1)
    preco = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.03, 500))) * 100, index=pd.date_range("2024-01-01", periods=500))
    pd.testing.assert_series_equal(modelo.zscore_preco(preco), modelo.zscore_preco(preco * 37))


def test_descrever_coeficientes():
    linha = pd.Series({"Coef_Adocao_Tempo": 5.8, "Coef_Onchain_Realizado": 0.96, "Coef_Onchain_Tempo": 0.21})
    texto = modelo.descrever_coeficientes(linha)
    assert "tempo^5.80" in texto and "realizado^0.96" in texto
