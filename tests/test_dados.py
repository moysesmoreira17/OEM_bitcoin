import os
import time

import pandas as pd
import pytest
import requests

from oem import dados
from oem.config import ATIVOS

BTC = ATIVOS["Bitcoin (BTC)"]
ETH = ATIVOS["Ethereum (ETH)"]


@pytest.fixture
def fuso_sao_paulo():
    anterior = os.environ.get("TZ")
    os.environ["TZ"] = "America/Sao_Paulo"
    time.tzset()
    yield
    if anterior is None:
        os.environ.pop("TZ")
    else:
        os.environ["TZ"] = anterior
    time.tzset()


def test_candle_binance_cai_no_dia_utc_certo(fuso_sao_paulo):
    # 2024-01-01 00:00 UTC = 2023-12-31 21:00 em São Paulo.
    idx = dados.ms_para_dias_utc([1704067200000])
    assert idx[0] == pd.Timestamp("2024-01-01")
    assert dados.segundos_para_dias_utc([1704067200])[0] == pd.Timestamp("2024-01-01")


def test_defasagem_de_publicacao():
    serie = pd.Series([1.0], index=pd.DatetimeIndex(["2024-01-01"]))
    assert dados.aplicar_defasagem(serie, 49).index[0] == pd.Timestamp("2024-02-19")


def test_combinar_usa_so_valores_ja_publicados(series):
    series = dict(series)
    m2 = series["M2"]
    series["M2"] = dados.aplicar_defasagem(m2, 49)
    base = dados.combinar_fontes(series)
    dia = base.index[300]
    esperado = m2[m2.index <= dia - pd.Timedelta(days=49)].iloc[-1]
    assert base.at[dia, "M2"] == esperado
    assert base.index.isin(series["Preco"].index).all()
    # Obrigatórias sempre preenchidas; opcionais (como o M2 defasado) podem começar depois.
    assert not base[["Preco", "PrecoCM", "MVRV", "BRL", "Realizado"]].isna().any().any()


def _buscador(series, falhar=()):
    def buscar(coluna, simbolo, inicio, chave, ativo_cm=None):
        if coluna in falhar:
            raise dados.ErroFonteDados(f"{coluna}: fora do ar")
        return series[coluna]

    return buscar


def test_falha_obrigatoria_nao_inventa_valores(series):
    base, falhas, _ = dados.carregar_base(BTC, "2020-01-01", "x", buscar=_buscador(series, falhar={"BRL"}))
    assert base is None and falhas == ["BRL: fora do ar"]


def test_falha_opcional_so_remove_a_coluna(series):
    base, falhas, avisos = dados.carregar_base(BTC, "2020-01-01", "x", buscar=_buscador(series, falhar={"NDX"}))
    assert base is not None and not falhas and avisos == ["NDX: fora do ar"]
    assert "NDX" not in base


def test_cada_ativo_pede_o_seu_codigo_na_coin_metrics(series):
    pedidas = []

    def buscar(coluna, simbolo, inicio, chave, ativo_cm=None):
        pedidas.append((coluna, ativo_cm))
        return series[coluna]

    dados.carregar_base(ETH, "2020-01-01", "x", buscar=buscar)
    assert ("MVRV", "eth") in pedidas and ("PrecoCM", "eth") in pedidas


def test_preco_antigo_vem_da_coin_metrics_e_realizado_e_preco_sobre_mvrv(series):
    series = dict(series)
    binance = series["Preco"].iloc[500:]  # a Binance só lista o par depois
    series["Preco"] = binance
    base = dados.combinar_fontes(series)
    antes = base.index[base.index < binance.index[0]]
    assert len(antes) > 0
    pd.testing.assert_series_equal(base.loc[antes, "Preco"], series["PrecoCM"].reindex(antes), check_names=False)
    depois = base.index[base.index >= binance.index[0]]
    pd.testing.assert_series_equal(base.loc[depois, "Preco"], binance.reindex(depois), check_names=False)
    dia = base.index[300]
    ontem = dia - pd.Timedelta(days=1)  # o MVRV chega com 1 dia de atraso
    assert base.at[dia, "Realizado"] == series["PrecoCM"][ontem] / series["MVRV"][ontem]


def test_fonte_opcional_mais_curta_nao_corta_o_historico(series):
    series = dict(series)
    series["Stablecoins"] = series["Stablecoins"].iloc[800:]
    base = dados.combinar_fontes(series)
    assert base.index[0] < series["Stablecoins"].index[0]
    assert base["Stablecoins"].isna().any()


def test_erro_do_fred_nao_expoe_a_chave(monkeypatch):
    class Resposta:
        status_code = 400

    monkeypatch.setattr(dados.requests, "get", lambda *a, **k: Resposta())
    monkeypatch.setattr(dados.time, "sleep", lambda s: None)
    with pytest.raises(dados.ErroFonteDados) as erro:
        dados.buscar_fred("DFII10", "CHAVE_SECRETA_123", "2024-01-01")
    assert "CHAVE_SECRETA_123" not in str(erro.value)
    assert "HTTP 400" in str(erro.value)


def test_timeout_vira_erro_de_fonte(monkeypatch):
    def estoura(*a, **k):
        raise requests.Timeout("lento")

    monkeypatch.setattr(dados.requests, "get", estoura)
    monkeypatch.setattr(dados.time, "sleep", lambda s: None)
    with pytest.raises(dados.ErroFonteDados, match="tempo esgotado"):
        dados.buscar_coinmetrics("btc", "CapMVRVCur", "2024-01-01")


def test_sem_chave_fred():
    with pytest.raises(dados.ErroFonteDados, match="não configurada"):
        dados.buscar_fred("WM2NS", None, "2024-01-01")
