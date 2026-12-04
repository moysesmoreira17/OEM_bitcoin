"""Parâmetros do modelo OEM por ativo e constantes globais."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

# Quanto histórico buscar, no máximo (16 anos: o BTC tem dados on-chain desde 2010).
# A busca é sempre feita a partir da mesma data (e não a partir do slider de meses)
# para que a estimação do modelo não mude quando você muda a janela exibida.
MESES_MAXIMOS = 192
DIAS_AQUECIMENTO = 400  # dados extras antes da janela (média móvel de 365 dias etc.)

# Defasagens de publicação: no backtest, um dado só pode ser usado a partir do dia
# em que ele foi publicado, não a partir da data a que ele se refere.
DEFASAGEM_JURO_DIAS = 1  # DFII10 (juro real de 10 anos): sai no dia útil seguinte
DEFASAGEM_M2_DIAS = 49  # WM2NS: o relatório H.6 sai uma vez por mês; usamos o pior caso
DEFASAGEM_ONCHAIN_DIAS = 1  # Coin Metrics: o dado diário fecha no dia seguinte

# Estimação do modelo: semanas de histórico antes da primeira estimativa.
MIN_SEMANAS_ESTIMACAO = 104
# Peso padrão do componente on-chain no valor justo (o resto vai para a adoção).
PESO_ONCHAIN_PADRAO = 0.5


@dataclass(frozen=True)
class ParametrosAtivo:
    """Os coeficientes do modelo não ficam aqui: são estimados com os dados.
    Aqui ficam só a estrutura e os limites aceitáveis de cada coeficiente."""

    nome: str
    ticker: str
    simbolo_binance: str
    ativo_coinmetrics: str  # código do ativo na Coin Metrics (preço histórico e MVRV)
    data_genesis: datetime  # início da curva de adoção (lei de potência no tempo)
    inicio_estimacao: datetime  # descarta os primeiros meses, de preço e on-chain ainda erráticos
    limites_adocao: tuple[float, float] = (0.0, 10.0)  # expoente da lei de potência no tempo
    limites_realizado: tuple[float, float] = (0.0, 2.0)  # elasticidade ao preço realizado
    limites_tempo_onchain: tuple[float, float] = (-5.0, 5.0)  # ajuste de tempo no componente on-chain


ATIVOS: dict[str, ParametrosAtivo] = {
    "Bitcoin (BTC)": ParametrosAtivo(
        nome="Bitcoin (BTC)",
        ticker="BTC",
        simbolo_binance="BTCUSDT",
        ativo_coinmetrics="btc",
        data_genesis=datetime(2009, 1, 3),
        inicio_estimacao=datetime(2011, 1, 1),
    ),
    # O Ethereum é Proof-of-Stake desde set/2022 e não tem halving: o modelo é o mesmo,
    # com a adoção contada desde o lançamento do ETH.
    "Ethereum (ETH)": ParametrosAtivo(
        nome="Ethereum (ETH)",
        ticker="ETH",
        simbolo_binance="ETHUSDT",
        ativo_coinmetrics="eth",
        data_genesis=datetime(2015, 7, 30),
        inicio_estimacao=datetime(2016, 1, 1),
    ),
}
