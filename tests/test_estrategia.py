import numpy as np
import pandas as pd
import pytest

from oem import estrategia, metricas
from oem.estrategia import COMPRA, MANTER, SATURACAO, VENDA, Parametros, decidir_acao, exposicao_alvo, faixa_exposicao

P = Parametros()
NAN = float("nan")


def test_faixa_segue_a_tendencia():
    assert faixa_exposicao(110.0, 100.0, P) == (0.5, 1.0)  # acima da média: metade de cima
    assert faixa_exposicao(90.0, 100.0, P) == (0.0, 0.5)  # abaixo: metade de baixo
    assert faixa_exposicao(90.0, NAN, P) == (0.0, 1.0)  # média ainda indefinida: faixa inteira
    from dataclasses import replace
    assert faixa_exposicao(90.0, 100.0, replace(P, media_tendencia=0)) == (0.0, 1.0)


def test_alvo_sobe_com_desconto_e_fica_na_faixa():
    centro, _ = exposicao_alvo(100.0, 100.0, 50.0, 0.0, P)  # no valor justo, acima da média
    assert centro == pytest.approx(0.75)
    barato, _ = exposicao_alvo(120.0, 100.0, 50.0, 0.0, P)
    caro, _ = exposicao_alvo(80.0, 100.0, 50.0, 0.0, P)
    assert caro < centro < barato <= 1.0
    assert barato == pytest.approx(0.75 + (P.risco / 2) * np.log(1.2))
    assert exposicao_alvo(1000.0, 100.0, 50.0, 0.0, P)[0] == 1.0  # limitado pelo teto


def test_saturacao_leva_ao_piso_e_nunca_compra():
    alvo, saturado = exposicao_alvo(200.0, 100.0, 50.0, P.z_limite, P)
    assert saturado and alvo == 0.5
    d = decidir_acao(200.0, 100.0, 50.0, 0.0, P.z_limite, caixa=1000.0, saldo_cripto=0.0, p=P)
    assert d.regime == SATURACAO and d.frac_compra == 0.0
    d = decidir_acao(200.0, 100.0, 50.0, 0.0, P.z_limite, caixa=0.0, saldo_cripto=100.0, p=P)
    assert d.regime == SATURACAO and d.frac_venda > 0


def test_compra_e_venda_sao_simetricas():
    # Carteira 50/50 (R$ 10.000), sem filtro de tendência; o alvo vai a 70% ou a 30%.
    from dataclasses import replace
    p = replace(P, media_tendencia=0)
    k = p.risco / 2
    compra = decidir_acao(100.0 * np.exp(0.2 / k), 100.0, NAN, 0.0, 0.0, 5000.0, 50.0, p)
    venda = decidir_acao(100.0 * np.exp(-0.2 / k), 100.0, NAN, 0.0, 0.0, 5000.0, 50.0, p)
    assert compra.regime == COMPRA and venda.regime == VENDA
    valor_compra = compra.frac_compra * 5000.0
    valor_venda = venda.frac_venda * 50.0 * 100.0
    assert valor_compra == pytest.approx(p.velocidade * 0.2 * 10000.0)
    assert valor_venda == pytest.approx(valor_compra)


def test_freio_de_momentum_so_desacelera():
    from dataclasses import replace
    p = replace(P, media_tendencia=0)
    args = (150.0, 100.0, NAN)
    normal = decidir_acao(*args, 0.0, 0.0, 10000.0, 0.0, p)
    em_queda = decidir_acao(*args, -0.10, 0.0, 10000.0, 0.0, p)
    em_alta = decidir_acao(*args, +0.10, 0.0, 10000.0, 0.0, p)
    assert em_queda.frac_compra == pytest.approx(normal.frac_compra * (1 - 0.10 * p.sensibilidade))
    assert em_alta.frac_compra == pytest.approx(normal.frac_compra)  # nunca acelera
    parado = decidir_acao(*args, -0.50, 0.0, 10000.0, 0.0, p)
    assert parado.regime == MANTER and parado.valor_desejado == 0.0


def test_ordem_minima():
    d = decidir_acao(150.0, 100.0, NAN, 0.0, 0.0, 100.0, 0.0, P)  # R$ 100: ordem de ~R$ 7
    assert d.regime == MANTER and 0 < d.valor_desejado < P.ordem_minima
    assert decidir_acao(150.0, 100.0, NAN, 0.0, 0.0, 0.0, 0.0, P).regime == MANTER  # carteira vazia


def _simular(precos, justos, aporte=1000.0, capital=5000.0):
    datas = pd.date_range("2024-01-01", periods=len(precos))
    zeros = np.zeros(len(precos))
    return estrategia.simular_estrategia(
        precos, justos, zeros, zeros, np.full(len(precos), np.nan), estrategia.chaves_mes(datas),
        P, capital, 0.0, aporte, 0.0,
    )


def test_simulacao_converge_para_o_alvo():
    # Preço = valor justo, sem média definida: alvo no meio da faixa (50%).
    precos = np.full(200, 100.0)
    res = _simular(precos, precos, aporte=0.0, capital=10000.0)
    exposicao = res.valor_cripto / res.patrimonio
    assert exposicao[0] == 0.0  # a ordem do primeiro dia só é executada no dia seguinte
    assert exposicao[1] == pytest.approx(P.velocidade * 0.5)
    # Para quando a ordem do dia ficaria abaixo da ordem mínima.
    folga = P.ordem_minima / (P.velocidade * 10000.0)
    assert 0.5 - folga - 1e-3 <= exposicao[-1] <= 0.5


def test_aportes_nao_contam_como_retorno():
    # Preço constante e igual ao valor justo: nenhum ganho real é possível.
    precos = np.full(120, 100.0)
    res = _simular(precos, precos)
    assert res.fluxos.sum() == pytest.approx(3000.0)  # fev, mar, abr
    m = metricas.calcular_metricas(res)
    assert m.retorno_twr == pytest.approx(0.0, abs=1e-12)
    assert m.sharpe == 0.0 and m.drawdown_maximo == pytest.approx(0.0, abs=1e-12)
    assert m.retorno_sobre_investido == pytest.approx(0.0, abs=1e-12)


def test_twr_manual():
    r = metricas.retornos_twr(np.array([100.0, 1100.0, 1210.0]), np.array([0.0, 1000.0, 0.0]))
    np.testing.assert_allclose(r, [0.0, 0.10])


def test_drawdown():
    assert metricas.drawdown_maximo(np.array([0.1, -0.5, 0.2])) == pytest.approx(-0.5)


def test_sortino_sem_perdas_e_zero():
    assert metricas.sortino(np.array([0.01, 0.02, 0.0])) == 0.0


def test_dca_benchmark():
    precos = np.array([100.0, 100.0, 200.0])
    datas = pd.DatetimeIndex(["2024-01-30", "2024-01-31", "2024-02-01"])
    res = estrategia.simular_dca(precos, estrategia.chaves_mes(datas), 1000.0, 0.0, 500.0, 0.0)
    assert res.cripto_final == pytest.approx(10 + 2.5)
    assert res.total_investido == pytest.approx(1500.0)
    assert res.patrimonio[-1] == pytest.approx(12.5 * 200)


def test_correlacao_semanal_de_retornos():
    datas = pd.date_range("2023-01-01", periods=400)
    rng = np.random.default_rng(1)
    a = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    b = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    df = pd.DataFrame({"A": a, "B": b, "A2": a * 3}, index=datas)
    assert metricas.correlacao_retornos_semanais(df, "A", "A2") == pytest.approx(1.0)
    assert abs(metricas.correlacao_retornos_semanais(df, "A", "B")) < 0.5
    assert np.isnan(metricas.correlacao_retornos_semanais(df, "A", "X"))
    assert metricas.correlacao_retornos(df, "A", "A2", 13) == pytest.approx(1.0)
    assert abs(metricas.correlacao_retornos(df, "A", "B", 4)) < 0.6


def test_ordem_executa_no_fechamento_seguinte():
    # Preço salta no dia 2: a compra decidida no dia 1 (a 100) é executada a 200.
    precos = np.array([100.0, 100.0, 200.0, 200.0])
    justos = precos * 3  # bem abaixo do valor justo: a regra quer comprar
    datas = pd.date_range("2024-01-10", periods=4)
    zeros = np.zeros(4)
    from dataclasses import replace
    p = replace(P, velocidade=1.0, media_tendencia=0, sensibilidade=0.0)
    res = estrategia.simular_estrategia(precos, justos, zeros, zeros, np.full(4, np.nan), estrategia.chaves_mes(datas),
                                        p, 10000.0, 0.0, 0.0, 0.0)
    assert res.valor_cripto[0] == 0.0
    comprado_dia1 = res.valor_cripto[1] / 100.0  # quantidade comprada a 100 (decidida no dia 0)
    assert comprado_dia1 > 0
