import numpy as np


def analisar_segmento(segmento: np.ndarray, media_global: float, std_global: float) -> dict:
    """
    Extrai métricas de (média), tendência e complexidade.
    """
    media_seg = float(np.mean(segmento))
    std_seg = float(np.std(segmento))
    comprimento_seg = len(segmento)

    # 1. Compara a média local com a global
    if media_seg > media_global + 0.3 * std_global:
        nivel = "high level"
    elif media_seg < media_global - 0.3 * std_global:
        nivel = "low level near baseline"
    else:
        nivel = "baseline level"

    # 2. Tendência: inclinação da reta ajustada (slope), normalizada pelo std global
    x = np.arange(comprimento_seg)
    # Criando um polinômio de grau 1 (reta) para ajustar o segmento (metodo dos minimos quadrados)
    slope = float(np.polyfit(x, segmento, deg=1)[0])
    # Normalização: variação total estimada no segmento dividida pelo desvio global
    variacao_normalizada = (slope * comprimento_seg) / (std_global + 1e-8)

    if variacao_normalizada > 0.5:
        tendencia = "rising"
    elif variacao_normalizada < -0.5:
        tendencia = "falling"
    else:
        tendencia = "stable"

    # 3. Complexidade / Oscilação: dispersão local comparada à dispersão global
    if std_seg > 0.35 * std_global:
        complexidade = "with noticeable oscillations"
    else:
        complexidade = "smooth"

    return {
        "nivel": nivel,
        "tendencia": tendencia,
        "complexidade": complexidade,
        "media": media_seg,
        "std": std_seg,
    }


def descrever_serie(serie: np.ndarray) -> str:
    """
    Gera uma descrição textual em inglês dividindo a série em início (25%), meio (50%) e fim (25%).
    """
    comprimento = len(serie)
    media_global = float(np.mean(serie))
    std_global = float(np.std(serie))

    # Divisão 25% / 50% / 25%
    idx_inicio_fim = int(0.25 * comprimento)
    idx_meio_fim = int(0.75 * comprimento)

    seg_inicio = serie[:idx_inicio_fim]
    seg_meio = serie[idx_inicio_fim:idx_meio_fim]
    seg_fim = serie[idx_meio_fim:]

    m_inicio = analisar_segmento(seg_inicio, media_global, std_global)
    m_meio = analisar_segmento(seg_meio, media_global, std_global)
    m_fim = analisar_segmento(seg_fim, media_global, std_global)

    # Identifica se no meio há pico pontual ou platô elevado
    max_meio = float(np.max(seg_meio))
    if max_meio > media_global + 0.8 * std_global:
        # Verifica se o topo se mantém por vários pontos (platô) ou desce logo (pico estreito)
        limiar_topo = max_meio - 0.25 * std_global
        pontos_no_topo = np.sum(seg_meio >= limiar_topo)
        tipo_elevacao = "a wide plateau" if pontos_no_topo >= (len(seg_meio) * 0.25) else "a sharp peak"
        desc_meio = f"rises significantly forming {tipo_elevacao} at a {m_meio['nivel']}"
    else:
        desc_meio = f"remains mostly at a {m_meio['nivel']} and is {m_meio['tendencia']}"

    # Montagem das frases comportamentais
    frase_inicio = f"Starts {m_inicio['tendencia']} at a {m_inicio['nivel']} ({m_inicio['complexidade']})."
    frase_meio = f"In the middle, it {desc_meio}."
    frase_fim = f"Toward the end, it transitions to a {m_fim['tendencia']} pattern settling at a {m_fim['nivel']}."

    return f"{frase_inicio} {frase_meio} {frase_fim}"


def gerar_descricoes_dataset(amostras: dict, estrategia: str = "dba") -> dict:
    descricoes = {}
    for classe, prototipos in amostras.items():
        serie_referencia = prototipos[estrategia]
        descricoes[str(classe)] = descrever_serie(serie_referencia)

    return descricoes
