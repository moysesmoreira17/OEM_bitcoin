import math
from dataclasses import replace

import numpy as np
import pandas as pd

from oem import modelo
from oem.config import ATIVOS, MIN_SEMANAS_ESTIMACAO

BTC = ATIVOS["Bitcoin (BTC)"]
ETH = ATIVOS["Ethereum (ETH)"]


def _base_com_modelo_conhecido(base, adocao=4.0, juro=-0.25, ruido=0.0, semente=3):
    """Preço gerado exatamente pela forma do modelo, com coeficientes conhecidos."""
    rng = np.random.default_rng(semente)
    x = modelo.regressores(base, BTC)
    log_y = -20.0 + adocao * x["Adocao"] + juro * x["Juro"] + ruido * rng.standard_normal(len(base))
    alterada = base.copy()
    alterada["Preco"] = np.exp(log_y) * modelo.liquidez_usd(base)
    return alterada


def test_estimador_recupera_coeficientes_conhecidos(base):
    df = modelo.calcular_oem(_base_com_modelo_conhecido(base), BTC)
    ultimo = df.iloc[-1]
    assert math.isclose(ultimo["Coef_Adocao"], 4.0, abs_tol=0.05)
    assert math.isclose(ultimo["Coef_Juro"], -0.25, abs_tol=0.02)
    validos = df.dropna(subset=["OEM"])
    assert np.allclose(validos["OEM_USD"], validos["Preco"], rtol=0.02)  # sem ruído, justo = preço


def test_lad_resiste_a_bolha():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(300), np.linspace(0, 3, 300)])
    y = 1.0 + 2.0 * x[:, 1] + 0.01 * rng.standard_normal(300)
    y[200:230] += 2.0  # 10% dos pontos numa "bolha"
    beta = modelo.regressao_lad(x, y)
    assert np.allclose(beta, [1.0, 2.0], atol=0.02)


def test_coeficientes_respeitam_limites(base):
    # Juro "ajudando" o preço (coeficiente positivo) não é aceito: fica no limite (0).
    df = modelo.calcular_oem(_base_com_modelo_conhecido(base, juro=+0.4), BTC)
    coef = df["Coef_Juro"].dropna()
    assert (coef <= BTC.limites_juro[1] + 1e-12).all() and (coef >= BTC.limites_juro[0] - 1e-12).all()
    assert np.isclose(coef.iloc[-1], 0.0)


def test_valor_justo_nao_olha_o_futuro(base):
    corte = base.index[900]
    alterada = base.copy()
    alterada.loc[alterada.index > corte, "Preco"] *= 5  # muda só o futuro
    a = modelo.calcular_oem(base, BTC)
    b = modelo.calcular_oem(alterada, BTC)
    ate_corte = a.index <= corte
    colunas = ["OEM_USD", "Coef_Intercepto", "Coef_Adocao", "Coef_Juro"]
    pd.testing.assert_frame_equal(a.loc[ate_corte, colunas], b.loc[ate_corte, colunas])
    assert not np.allclose(a["OEM_USD"].iloc[-1], b["OEM_USD"].iloc[-1])


def test_sem_estimativa_antes_do_minimo_de_semanas(base):
    df = modelo.calcular_oem(base, BTC)
    primeiro_valido = df["OEM"].first_valid_index()
    semanas = (primeiro_valido - df.index[0]).days / 7
    assert MIN_SEMANAS_ESTIMACAO - 1 <= semanas <= MIN_SEMANAS_ESTIMACAO + 1
    janela = modelo.recortar_janela(df, base.index[0])
    assert janela["OEM"].notna().all() and janela.index[0] == primeiro_valido


def test_dificuldade_so_entra_quando_ligada(base):
    alterada = base.copy()
    alterada["Diff"] = alterada["Diff"] * 10
    for ativo in (BTC, ETH):
        a, b = modelo.calcular_oem(base, ativo), modelo.calcular_oem(alterada, ativo)
        pd.testing.assert_series_equal(a["OEM_USD"], b["OEM_USD"])
        assert "Coef_Dificuldade" not in a
    com_dif = modelo.calcular_oem(base, replace(BTC, usa_dificuldade=True))
    assert "Coef_Dificuldade" in com_dif and com_dif["OEM"].notna().any()


def test_eth_conta_adocao_desde_o_proprio_lancamento(base):
    x_btc, x_eth = modelo.regressores(base, BTC), modelo.regressores(base, ETH)
    assert (x_eth["Adocao"] < x_btc["Adocao"]).all()


def test_juro_negativo_nao_explode_o_valor_justo(base):
    # O modelo antigo tinha um polo em juro real de -0,5%. Agora o efeito é suave.
    df = modelo.calcular_oem(_base_com_modelo_conhecido(base), BTC)
    linha = df.dropna(subset=["OEM"]).iloc[-1]
    adocao = modelo.regressores(base, BTC)["Adocao"].iloc[-1]

    def valor(r):
        return math.exp(linha["Coef_Intercepto"] + linha["Coef_Adocao"] * adocao + linha["Coef_Juro"] * r)

    # Juro real de -0,45% para -0,55%: no modelo antigo o valor justo saltava 50%.
    assert valor(-0.55) / valor(-0.45) < 1.1
    # Mesmo no limite aceito, +1 p.p. de juro real tira menos da metade do valor justo.
    assert 1 - math.exp(BTC.limites_juro[0]) < 0.5


def test_zscore_preco_constante_e_zero():
    preco = pd.Series(100.0, index=pd.date_range("2024-01-01", periods=400))
    assert (modelo.zscore_preco(preco) == 0).all()


def test_zscore_em_log_nao_depende_da_escala():
    rng = np.random.default_rng(1)
    preco = pd.Series(np.exp(np.cumsum(rng.normal(0, 0.03, 500))) * 100, index=pd.date_range("2024-01-01", periods=500))
    pd.testing.assert_series_equal(modelo.zscore_preco(preco), modelo.zscore_preco(preco * 37))


def test_descrever_coeficientes():
    texto = modelo.descrever_coeficientes(pd.Series({"Coef_Adocao": 4.0, "Coef_Juro": np.log(0.8)}))
    assert "tempo^4.00" in texto and "-20%" in texto


def test_oem_com_dxy_atual():
    assert math.isclose(modelo.oem_com_dxy_atual(1000.0, 100.0, 110.0), 1000.0 * 100 / 110)
    assert np.isclose(modelo.oem_com_dxy_atual(1000.0, 40.0, 45.0), 1000.0)  # piso de 50 nos dois


def test_nasdaq_opcional_entra_como_regressor(base):
    com = modelo.calcular_oem(base, replace(BTC, usa_nasdaq=True))
    assert "Coef_Nasdaq" in com and com["OEM"].notna().any()
    coef = com["Coef_Nasdaq"].dropna()
    assert (coef >= BTC.limites_nasdaq[0]).all() and (coef <= BTC.limites_nasdaq[1]).all()
    assert "Coef_Nasdaq" not in modelo.calcular_oem(base, BTC)
