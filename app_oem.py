import hmac

import streamlit as st
import pandas as pd
from dateutil.relativedelta import relativedelta

from oem import carregamento, modelo, telas
from oem.config import ATIVOS, MESES_MAXIMOS, PESO_ONCHAIN_PADRAO
from oem.estrategia import Parametros

# ==========================================
# 0. PORTA DO COFRE (LOGIN INSTITUCIONAL)
# ==========================================
st.set_page_config(page_title="Terminal Quantitativo OEM (BRL)", layout="wide")

# Chaves dos segredos que são configuração, não usuários.
CHAVES_DE_CONFIGURACAO = {"FRED_API_KEY", "usuarios"}


def credenciais_validas(usuario: str, senha: str) -> bool:
    """Usuários ficam na seção [usuarios] dos segredos (usuario = "senha").
    Enquanto ela não existir, vale o formato antigo (usuario = "senha" na raiz),
    mas nunca uma chave de configuração como a FRED_API_KEY."""
    if not usuario or not senha:
        return False
    if "usuarios" in st.secrets:
        usuarios = dict(st.secrets["usuarios"])
    else:
        usuarios = {k: v for k, v in st.secrets.items() if k not in CHAVES_DE_CONFIGURACAO}
    esperado = usuarios.get(usuario)
    if not isinstance(esperado, str):
        return False
    return hmac.compare_digest(esperado.encode("utf-8"), senha.encode("utf-8"))


if 'autenticado' not in st.session_state:
    st.session_state.autenticado = False

if not st.session_state.autenticado:
    c1, c2, c3 = st.columns([1, 1, 1])
    with c2:
        st.markdown("<br><br><br>", unsafe_allow_html=True)
        st.title("🔐 Terminal OEM")
        st.markdown("Acesso restrito. Insira suas credenciais institucionais.")
        
        usuario = st.text_input("Usuário")
        senha = st.text_input("Senha", type="password")
        
        if st.button("Autenticar", use_container_width=True):
            if credenciais_validas(usuario, senha):
                st.session_state.autenticado = True
                st.rerun() 
            else:
                st.error("Credenciais inválidas. Acesso negado.")
    st.stop()

# ==========================================
# 1. MEMÓRIA DE SESSÃO DA ESTRATÉGIA
# ==========================================
PADROES = Parametros()
for chave, valor in {
    "opt_risco": PADROES.risco,
    "opt_janela": PADROES.janela_momentum,
    "opt_sens": PADROES.sensibilidade,
    "opt_media": PADROES.media_tendencia,
    "opt_vel": int(round(PADROES.velocidade * 100)),
    "opt_zscore": PADROES.z_limite,
}.items():
    if chave not in st.session_state:
        st.session_state[chave] = valor

FRED_API_KEY = st.secrets.get("FRED_API_KEY")

# ==========================================
# 2. INTERFACE: SELEÇÃO DE ATIVO E CONTROLES
# ==========================================
st.sidebar.title("⚙️ Controle OEM")
ativo = ATIVOS[st.sidebar.selectbox("🪙 Ativo Operacional", list(ATIVOS))]
ticker_curto = ativo.ticker

ABAS = {
    "Monitoramento Live": telas.tela_monitoramento,
    "🧪 Backtest Histórico": telas.tela_backtest,
    "🔥 Otimizador Walk-Forward": telas.tela_otimizador,
    "🧠 IA Auto-Tuning (MLP Neural)": telas.tela_previsao,
}
aba_selecionada = st.sidebar.radio("Modo", list(ABAS))
meses = st.sidebar.slider(
    "Janela Histórica (Meses)", 1, MESES_MAXIMOS, 48, step=1,
    help="Até 16 anos. O valor justo começa quando o modelo já tem 2 anos de dados para ser estimado "
    "(BTC: fim de 2012; ETH: início de 2018).",
)

st.sidebar.markdown("---")
st.sidebar.subheader(f"💼 Seu Portfólio Live ({ticker_curto})")
caixa = st.sidebar.number_input("Saldo em Caixa (BRL)", min_value=0.0, value=100.0, step=50.0)
saldo_cripto = st.sidebar.number_input(f"Saldo em {ticker_curto}", min_value=0.0, value=0.0, step=0.01, format="%.4f")

st.sidebar.markdown("---")
st.sidebar.subheader("🎯 Exposição-Alvo")
faixa = st.sidebar.slider(
    f"Faixa de exposição em {ticker_curto} (%)", 0, 100, (0, 100), step=5,
    help="Fração do patrimônio (caixa + cripto) que fica em cripto. Com o preço acima da média de tendência, "
    "o alvo fica na metade de cima da faixa; abaixo dela, na metade de baixo.",
)
media_tendencia = st.sidebar.slider(
    "Média de Tendência (Dias)", 0, 365, int(st.session_state.opt_media), step=10,
    help="Média móvel do preço que define a metade da faixa. 0 desliga o filtro de tendência.",
)
risco = st.sidebar.slider(
    "Agressividade (peso do valor justo)", 0.0, 5.0, float(st.session_state.opt_risco), step=0.5,
    help="Quanto o desconto frente ao valor justo move o alvo dentro da metade da faixa: "
    "alvo = centro + agressividade/2 × log(justo/preço). 0 ignora o valor justo.",
)
velocidade = st.sidebar.slider(
    "Velocidade (% do caminho por dia)", 1, 100, int(st.session_state.opt_vel),
    help="A cada dia a ordem cobre só essa fração da distância até o alvo, nos dois sentidos.",
) / 100.0

st.sidebar.subheader("⏱️ Freios")
janela_cin = st.sidebar.slider("Janela Momentum (Dias)", 1, 30, int(st.session_state.opt_janela))
sensibilidade = st.sidebar.slider(
    "Freio de Momentum", 0.0, 10.0, float(st.session_state.opt_sens), step=0.5,
    help="Desacelera compras quando o preço vem caindo e vendas quando vem subindo. Nunca acelera. 0 desliga.",
)
z_score_limite = st.sidebar.slider(
    "Limite Crítico do Z-Score de Preço", 2.0, 8.0, float(st.session_state.opt_zscore), step=0.5,
    help="Distância do log do preço até a sua média de 365 dias, em desvios-padrão. No limite, o alvo vai "
    "para o piso da faixa. Não é o MVRV on-chain.",
)

st.sidebar.subheader("🧮 Modelo")
peso_onchain = st.sidebar.slider(
    "Peso do on-chain no valor justo (%)", 0, 100, int(round(PESO_ONCHAIN_PADRAO * 100)), step=5,
    help="Valor justo = média (geométrica) entre o componente on-chain (preço realizado, acompanha o mercado) "
    "e o de adoção (lei de potência, âncora lenta). Mais on-chain: mais correlação com o preço. "
    "Mais adoção: desconto mais útil como sinal (nos testes de 2013 a 2026).",
) / 100.0
st.sidebar.caption(
    f"Os coeficientes do valor justo do {ticker_curto} são estimados toda semana só com as semanas "
    "anteriores (sem olhar o futuro). Nenhum é escolhido à mão."
)

st.sidebar.markdown("---")
if st.sidebar.button("Sair (Logout)", width="stretch"):
    st.session_state.autenticado = False
    st.rerun()
st.sidebar.caption(telas.AVISO_LEGAL)

parametros = Parametros(
    risco=risco,
    sensibilidade=sensibilidade,
    janela_momentum=janela_cin,
    z_limite=z_score_limite,
    exposicao_min=faixa[0] / 100.0,
    exposicao_max=faixa[1] / 100.0,
    media_tendencia=media_tendencia,
    velocidade=velocidade,
)

# ==========================================
# 3. DADOS E MODELO
# ==========================================
with st.spinner("🔄 Conectando aos servidores de dados..."):
    base, falhas_obrigatorias, falhas_opcionais = carregamento.carregar_base(ativo, FRED_API_KEY)

if base is None:
    st.error(
        "🛑 Não foi possível calcular o valor justo: fontes obrigatórias falharam. "
        "Nenhum valor substituto foi usado, para não exibir números falsos."
    )
    st.markdown("\n".join(f"- {falha}" for falha in falhas_obrigatorias))
    st.info("As fontes que funcionaram ficam guardadas. As que falharam são tentadas de novo em 2 minutos, ou agora pelo botão abaixo.")
    if st.button("🔄 Tentar novamente"):
        carregamento.limpar_falhas()
        st.rerun()
    st.stop()

if falhas_opcionais:
    st.warning(f"⚠️ Fontes opcionais indisponíveis (algumas correlações e gráficos ficam de fora): {', '.join(falhas_opcionais)}")

df_completo = modelo.aplicar_peso(carregamento.estimar_componentes(base, ativo.nome), peso_onchain)
inicio_janela = pd.Timestamp.now().normalize() - relativedelta(months=meses)
df_janela = modelo.recortar_janela(df_completo, inicio_janela)

if len(df_janela) < 2:
    st.error("🛑 Não há dados suficientes nesta janela (o modelo precisa de 2 anos de histórico antes da primeira estimativa).")
    st.stop()
if df_janela.index[0] > inicio_janela + pd.Timedelta(days=7):
    st.caption(f"ℹ️ Os dados disponíveis começam em {df_janela.index[0]:%d/%m/%Y}.")

contexto = telas.Contexto(
    ativo=ativo,
    df=df_janela,
    df_completo=df_completo,
    meses=meses,
    params=parametros,
    caixa=caixa,
    saldo_cripto=saldo_cripto,
    peso_onchain=peso_onchain,
)
ABAS[aba_selecionada](contexto)
st.caption(telas.AVISO_LEGAL)
