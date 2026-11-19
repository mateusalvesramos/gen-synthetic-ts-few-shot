import re
import numpy as np
from pathlib import Path
from src.ollama_client import chamar_ollama

def validar_resposta(texto_resposta: str, comprimento: int, classe_alvo: str):
    primeira_linha = texto_resposta.strip().splitlines()[0] if texto_resposta.strip() else ""
    parte_numerica = primeira_linha.split(":")[0]

    # Captura inteiros e decimais (positivos ou negativos)
    numeros = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", parte_numerica)

    if len(numeros) != comprimento:
        return None

    valores = np.round([float(n) for n in numeros], 4)
    return ",".join(f"{v:.4f}" for v in valores) + f":{classe_alvo}"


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

        texto_bruto = chamar_ollama(
            prompt=prompt,
            classe_alvo=classe_alvo,
            modelo=modelo,
            comprimento=comprimento,
            temperatura=temperatura,
        )

        serie_validada = validar_resposta(texto_bruto, comprimento, classe_alvo)

        if serie_validada is not None:
            print(f"  [OK] Série válida obtida na tentativa {tentativa}!")
            return serie_validada, tentativa

        print(f"  [Aviso] Tentativa {tentativa} gerou formato/comprimento inválido.")

    print(f"  [Falha] Não foi possível gerar série válida após {max_tentativas} tentativas.")
    return None, max_tentativas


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
