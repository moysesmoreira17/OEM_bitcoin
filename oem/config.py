"""Parâmetros do modelo OEM por ativo e constantes globais."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

# Quanto histórico buscar, no máximo. A busca é sempre feita a partir da mesma data
# (e não a partir do slider de meses) para que o Z-Score e a estimação do modelo
# não mudem quando você muda a janela exibida.
MESES_MAXIMOS = 120
DIAS_AQUECIMENTO = 400  # dados extras antes da janela (média móvel de 365 dias etc.)

# Defasagens de publicação: no backtest, um dado só pode ser usado a partir do dia
# em que ele foi publicado, não a partir da data a que ele se refere.
# DFII10 (juro real de 10 anos): sai no dia útil seguinte.
DEFASAGEM_JURO_DIAS = 1
# WM2NS (M2 semanal): o Fed publica o relatório H.6 uma vez por mês, então uma
# semana pode levar de ~2 a ~7 semanas para aparecer. Usamos o pior caso.
DEFASAGEM_M2_DIAS = 49

# Estimação do modelo: semanas de histórico antes da primeira estimativa.
MIN_SEMANAS_ESTIMACAO = 104


@dataclass(frozen=True)
class ParametrosAtivo:
    """Os coeficientes do modelo não ficam aqui: são estimados com os dados.
    Aqui ficam só a estrutura e os limites aceitáveis de cada coeficiente."""

    nome: str
    ticker: str
    simbolo_binance: str
    data_genesis: datetime  # início da curva de adoção (lei de potência no tempo)
    # Inclui a dificuldade de mineração como regressor. Desligado por padrão: a
    # dificuldade segue o próprio preço (mineradores ligam máquinas quando dá lucro)
    # e cresce com a eficiência dos ASICs, então ela torna o valor justo circular.
    usa_dificuldade: bool = False
    # Inclui o Nasdaq 100 como regressor (apetite a risco). Deixa o valor justo mais colado
    # ao preço, mas nos testes de 2021 a 2026 o desconto passou a prever na direção errada.
    usa_nasdaq: bool = False
    # Limites dos coeficientes (o estimador não sai deles):
    limites_adocao: tuple[float, float] = (0.0, 10.0)  # expoente da lei de potência no tempo
    limites_juro: tuple[float, float] = (-0.6, 0.0)  # variação de log(valor) por p.p. de juro real
    limites_dificuldade: tuple[float, float] = (0.0, 1.5)  # elasticidade à dificuldade
    limites_nasdaq: tuple[float, float] = (0.0, 2.0)  # elasticidade ao Nasdaq 100


ATIVOS: dict[str, ParametrosAtivo] = {
    "Bitcoin (BTC)": ParametrosAtivo(
        nome="Bitcoin (BTC)",
        ticker="BTC",
        simbolo_binance="BTCUSDT",
        data_genesis=datetime(2009, 1, 3),
    ),
    # O Ethereum é Proof-of-Stake desde set/2022 (sem mineração) e não tem halving:
    # o modelo é o mesmo do BTC, com a adoção contada desde o lançamento do ETH.
    "Ethereum (ETH)": ParametrosAtivo(
        nome="Ethereum (ETH)",
        ticker="ETH",
        simbolo_binance="ETHUSDT",
        data_genesis=datetime(2015, 7, 30),
    ),
}
