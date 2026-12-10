import json
import re
import time
import numpy as np
from pathlib import Path
from collections.abc import Callable
from src.ollama_client import chamar_ollama


def validar_resposta_json(
    texto_resposta: str,
    comprimento: int,
) -> tuple[list[float] | None, str | None]:
    try:
        resposta = json.loads(texto_resposta)
    except json.JSONDecodeError as erro:
        return None, f"JSON inválido: {erro.msg}."

    if not isinstance(resposta, dict) or set(resposta) != {"values"}:
        return None, 'A resposta deve ser um objeto JSON com apenas a propriedade "values".'

    valores = resposta["values"]
    if not isinstance(valores, list):
        return None, '"values" deve ser um array.'
    if len(valores) != comprimento:
        return None, (
            f'"values" contém {len(valores)} números; eram esperados {comprimento}.'
        )
    if any(
        isinstance(valor, bool) or not isinstance(valor, (int, float))
        for valor in valores
    ):
        return None, '"values" deve conter apenas números.'

    try:
        valores = [float(valor) for valor in valores]
    except (OverflowError, ValueError):
        return None, '"values" contém um número fora do intervalo suportado.'

    if not np.all(np.isfinite(valores)):
        return None, '"values" contém valores não finitos.'

    return valores, None


def validar_resposta(texto_resposta: str, comprimento: int, classe_alvo: str):
    primeira_linha = texto_resposta.strip().splitlines()[0] if texto_resposta.strip() else ""
    parte_numerica = primeira_linha.split(":")[0]

    # Captura inteiros e decimais (positivos ou negativos)
    numeros = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", parte_numerica)

    if len(numeros) != comprimento:
        return None

    valores = np.round([float(n) for n in numeros], 4)
    return ",".join(f"{v:.4f}" for v in valores) + f":{classe_alvo}"


def validar_resposta_lote(
    texto_resposta: str,
    comprimento: int,
    classe_alvo: str,
    quantidade_esperada: int,
) -> list[str]:
    """
    Extrai até a quantidade esperada de séries válidas de uma resposta multilinha.
    """
    if quantidade_esperada < 1:
        raise ValueError("quantidade_esperada must be at least 1.")

    series_validas = []
    for linha in texto_resposta.strip().splitlines():
        partes = linha.strip().split(":")
        if len(partes) != 2 or partes[1].strip() != classe_alvo:
            continue

        valores_texto = partes[0].split(",")
        if len(valores_texto) != comprimento:
            continue

        try:
            valores = np.asarray([float(valor.strip()) for valor in valores_texto])
        except ValueError:
            continue

        if not np.all(np.isfinite(valores)):
            continue

        valores = np.round(valores, 4)
        serie_validada = ",".join(f"{valor:.4f}" for valor in valores)
        series_validas.append(f"{serie_validada}:{classe_alvo}")

        if len(series_validas) == quantidade_esperada:
            break

    return series_validas


def gerar_serie_com_retentativas(
    prompt: str,
    classe_alvo: str,
    modelo: str,
    comprimento: int,
    max_tentativas: int = 3,
    temperatura: float = 0.7,
):
    """
    Tenta gerar uma série válida com o LLM até `max_tentativas` vezes.
    """
    for tentativa in range(1, max_tentativas + 1):
        print(f"  -> Tentativa {tentativa}/{max_tentativas} para a classe {classe_alvo}...")

        inicio = time.perf_counter()

        texto_bruto = chamar_ollama(
            prompt=prompt,
            classe_alvo=classe_alvo,
            modelo=modelo,
            comprimento=comprimento,
            temperatura=temperatura,
        )

        tempo_gasto = time.perf_counter() - inicio

        serie_validada = validar_resposta(texto_bruto, comprimento, classe_alvo)

        if serie_validada is not None:
            print(f"  [OK] Série válida obtida na tentativa {tentativa}! (Tempo: {tempo_gasto:.2f}s)")
            return serie_validada, tentativa

        # Diagnóstico detalhado em caso de erro
        primeira_linha = texto_bruto.strip().splitlines()[0] if texto_bruto.strip() else ""
        numeros_encontrados = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", primeira_linha.split(":")[0])

        print(f"\n  [Aviso] Tentativa {tentativa} gerou formato/comprimento inválido! (Tempo: {tempo_gasto:.2f}s)")
        print(f"  -> Quantidade de números encontrados: {len(numeros_encontrados)} (esperado: {comprimento})")
        print("  -> Resposta bruta do modelo:")
        print("  " + "-" * 50)
        print(f"  {texto_bruto}")
        print("  " + "-" * 50 + "\n")

    print(f"  [Falha] Não foi possível gerar série válida após {max_tentativas} tentativas.")
    return None, max_tentativas


def gerar_lote_com_retentativas(
    criar_prompt: Callable[[int], str],
    classe_alvo: str,
    modelo: str,
    comprimento: int,
    quantidade_series: int,
    max_tentativas: int = 3,
    temperatura: float = 0.7,
) -> tuple[list[str], int]:
    """
    Gera um lote e repete chamadas apenas para completar séries que faltaram.
    """
    if quantidade_series < 1:
        raise ValueError("quantidade_series must be at least 1.")
    if max_tentativas < 1:
        raise ValueError("max_tentativas must be at least 1.")

    series_validas = []
    chamadas = 0

    for tentativa in range(1, max_tentativas + 1):
        faltantes = quantidade_series - len(series_validas)
        if faltantes == 0:
            break

        print(
            f"  -> Tentativa {tentativa}/{max_tentativas}: "
            f"solicitando {faltantes} série(s) da classe {classe_alvo}..."
        )
        inicio = time.perf_counter()
        texto_bruto = chamar_ollama(
            prompt=criar_prompt(faltantes),
            classe_alvo=classe_alvo,
            modelo=modelo,
            comprimento=comprimento,
            temperatura=temperatura,
            quantidade_series=faltantes,
        )
        tempo_gasto = time.perf_counter() - inicio
        chamadas += 1

        novas_series = validar_resposta_lote(
            texto_bruto,
            comprimento,
            classe_alvo,
            faltantes,
        )
        series_validas.extend(novas_series)

        print(
            f"  -> {len(novas_series)} série(s) válida(s) nesta chamada "
            f"(Tempo: {tempo_gasto:.2f}s)."
        )
        if not novas_series:
            print("  [Aviso] Nenhuma série válida retornada nesta tentativa.")

    if len(series_validas) == quantidade_series:
        print(f"  [OK] Lote completo: {len(series_validas)} série(s).")
    else:
        print(
            f"  [Aviso] Lote incompleto: {len(series_validas)}/{quantidade_series} "
            "séries válidas."
        )

    return series_validas, chamadas


def salvar_arquivo_ts(
    caminho_saida: Path,
    series: list[str],
    nome_dataset: str,
    comprimento: int,
    classes: list[str],
):
    """
    Escreve a lista de séries geradas em formato .ts (compatível com o padrão aeon/UCR).
    """
    caminho_saida.parent.mkdir(parents=True, exist_ok=True)
    classes_str = " ".join(str(c) for c in classes)

    cabecalho = f"""@problemName {nome_dataset}
@timeStamps false
@missing false
@univariate true
@equalLength true
@seriesLength {comprimento}
@classLabel true {classes_str}
@data
"""
    with open(caminho_saida, "w", encoding="utf-8") as f:
        f.write(cabecalho)
        for s in series:
            f.write(s + "\n")

    print(f"[Salvo] Base sintética gravada em: {caminho_saida} ({len(series)} séries)")
