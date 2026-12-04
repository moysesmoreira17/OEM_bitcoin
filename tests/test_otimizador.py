import numpy as np
import pandas as pd
import pytest

from oem import modelo, otimizador
from oem.config import ATIVOS
from oem.estrategia import Parametros

BTC = ATIVOS["Bitcoin (BTC)"]
GRADE_PEQUENA = {"janelas": [7, 14], "riscos": [0.0, 2.0], "sensibilidades": [0.0, 5.0], "medias": [0, 100], "velocidades": [0.05, 0.3]}
CARTEIRA = otimizador.Carteira(5000.0, 0.0, 1000.0, 0.001)


@pytest.fixture
def df(base):
    return modelo.recortar_janela(modelo.calcular_oem(base, BTC), base.index[0])


def test_otimizador_nao_usa_o_periodo_de_teste(df):
    a = otimizador.otimizar_walk_forward(df, 0.7, CARTEIRA, Parametros(), grade=GRADE_PEQUENA)
    corte = otimizador.indice_corte(len(df), 0.7)
    alterado = df.copy()
    alterado.iloc[corte:, alterado.columns.get_loc("Mercado")] *= 3  # muda só o teste
    b = otimizador.otimizar_walk_forward(alterado, 0.7, CARTEIRA, Parametros(), grade=GRADE_PEQUENA)

    pd.testing.assert_frame_equal(a.grade, b.grade)  # ranking idêntico
    assert not np.allclose(a.melhores["Retorno TWR Teste"], b.melhores["Retorno TWR Teste"])
    assert a.fim_treino < a.inicio_teste
    assert len(a.melhores) == 5


def test_otimizador_recusa_periodo_curto(df):
    with pytest.raises(ValueError, match="curto"):
        otimizador.otimizar_walk_forward(df.iloc[:100], 0.7, CARTEIRA, Parametros(), grade=GRADE_PEQUENA)
