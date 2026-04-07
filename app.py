import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fourier Interativo", layout="wide")

st.title("Análise de Sinal com Transformada de Fourier")
st.markdown("Ajuste as frequências e o ruído para visualizar o sinal no tempo e na frequência.")

# ==============================
# SIDEBAR
# ==============================
st.sidebar.header("Parâmetros do Sinal")

fs = st.sidebar.slider("Taxa de amostragem (Hz)", 200, 5000, 1000, 100)
duracao = st.sidebar.slider("Duração do sinal (s)", 1, 5, 1, 1)

f1 = st.sidebar.slider("Frequência 1 (Hz)", 1, 50, 5)
a1 = st.sidebar.slider("Amplitude 1", 0.0, 5.0, 1.0, 0.1)

f2 = st.sidebar.slider("Frequência 2 (Hz)", 1, 50, 10)
a2 = st.sidebar.slider("Amplitude 2", 0.0, 5.0, 0.5, 0.1)

f3 = st.sidebar.slider("Frequência 3 (Hz)", 1, 50, 15)
a3 = st.sidebar.slider("Amplitude 3", 0.0, 5.0, 0.3, 0.1)

nivel_ruido = st.sidebar.slider("Intensidade do ruído", 0.0, 3.0, 0.5, 0.1)

mostrar_puro = st.sidebar.checkbox("Mostrar sinal puro", value=True)
mostrar_ruidoso = st.sidebar.checkbox("Mostrar sinal com ruído", value=True)

# ==============================
# GERAÇÃO DO SINAL
# ==============================
t = np.linspace(0, duracao, int(fs * duracao), endpoint=False)

x_puro = (
    a1 * np.cos(2 * np.pi * f1 * t) +
    a2 * np.cos(2 * np.pi * f2 * t) +
    a3 * np.cos(2 * np.pi * f3 * t)
)

ruido = nivel_ruido * np.random.randn(len(t))
x_ruidoso = x_puro + ruido

# ==============================
# FFT
# ==============================
def calcular_fft(sinal, fs):
    X = np.fft.fft(sinal)
    freqs = np.fft.fftfreq(len(sinal), d=1/fs)
    mask = freqs >= 0
    return freqs[mask], np.abs(X[mask])

freqs_puro, X_puro = calcular_fft(x_puro, fs)
freqs_ruidoso, X_ruidoso = calcular_fft(x_ruidoso, fs)

# ==============================
# LAYOUT
# ==============================
col1, col2 = st.columns(2)

with col1:
    st.subheader("Domínio do Tempo")
    fig1, ax1 = plt.subplots(figsize=(10, 4))

    if mostrar_puro:
        ax1.plot(t, x_puro, label="Sinal puro")

    if mostrar_ruidoso:
        ax1.plot(t, x_ruidoso, label="Sinal com ruído", alpha=0.8)

    ax1.set_xlabel("Tempo (s)")
    ax1.set_ylabel("Amplitude")
    ax1.set_title("Sinal no Tempo")
    ax1.grid(True)
    ax1.legend()
    st.pyplot(fig1)

with col2:
    st.subheader("Domínio da Frequência")
    fig2, ax2 = plt.subplots(figsize=(10, 4))

    if mostrar_puro:
        ax2.stem(freqs_puro, X_puro, basefmt=" ", label="FFT sinal puro")

    if mostrar_ruidoso:
        ax2.stem(freqs_ruidoso, X_ruidoso, basefmt=" ", label="FFT sinal com ruído")

    ax2.set_xlim(0, max(60, f1, f2, f3) + 10)
    ax2.set_xlabel("Frequência (Hz)")
    ax2.set_ylabel("Magnitude")
    ax2.set_title("Espectro de Frequência")
    ax2.grid(True)
    st.pyplot(fig2)

# ==============================
# EXPLICAÇÃO DIDÁTICA
# ==============================
st.markdown("---")
st.subheader("Interpretação")

st.markdown(f"""
- O sinal foi construído com três componentes de frequência: **{f1} Hz**, **{f2} Hz** e **{f3} Hz**.
- No gráfico da frequência, essas componentes aparecem como **picos espectrais**.
- O ruído espalha energia por várias frequências e dificulta a identificação visual do sinal.
- Mesmo com ruído, a Transformada de Fourier ainda permite detectar as frequências dominantes.
""")