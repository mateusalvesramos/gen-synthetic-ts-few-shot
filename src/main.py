import re
import numpy as np
from pathlib import Path

from src.data_loader import carregar_dataset, extrair_amostras
from src.prompt_builder import montar_prompt
from src.ollama_client import chamar_ollama


BASE_DIR = Path(__file__).resolve().parent.parent
gunpoint_dataset = BASE_DIR / "data" / "gunpoint" / "GunPoint_TRAIN.ts"


def validar_resposta(texto_resposta: str, comprimento: int, classe_alvo: str):
    primeira_linha = texto_resposta.strip().splitlines()[0] if texto_resposta.strip() else ""
    parte_numerica = primeira_linha.split(":")[0]

    # Captura inteiros e decimais (positivos ou negativos)
    numeros = re.findall(r"[-+]?\d*\.\d+|[-+]?\d+", parte_numerica)

    if len(numeros) != comprimento:
        return None

    valores = np.round([float(n) for n in numeros], 4)
    return ",".join(f"{v:.4f}" for v in valores) + f":{classe_alvo}"


if __name__ == "__main__":

    COMPRIMENTO = 150
    CLASSE_ALVO = "1"
    MODELO = "gemma3:4b"

    X_train_GunPoint, y_train_GunPoint = carregar_dataset(str(gunpoint_dataset))

    info_gunpoint = {
        "description": "The time series represent the x-axis coordinates based on the centroid of the right hand of an actor and an actress, either drawing a gun or simply pointing with a finger, extracted from videos.",
        "num_classes": 2,
        "class_names": "1 (Gun-Draw) and 2 (Point)",
        "class_distribution": "24 class 1, 26 class 2",
        "classes_description": "1 (Gun-Draw), which represents when the actor actually draws a replica gun, and 2 (Point), which represents when the actor only points at the target with their index finger."
    }

    amostras = extrair_amostras(X_train_GunPoint, y_train_GunPoint)
    prompt = montar_prompt(
        amostras=amostras,
        info_dataset=info_gunpoint,
        estrategia="dba",
        classe_alvo=CLASSE_ALVO,
        comprimento=COMPRIMENTO,
    )

    print(f"few-shot DBA:\n{amostras['1']['dba']}")
    resposta = chamar_ollama(
        prompt=prompt,
        classe_alvo=CLASSE_ALVO,
        modelo=MODELO,
        comprimento=COMPRIMENTO,
    )
    resposta_validada = validar_resposta(resposta, COMPRIMENTO, CLASSE_ALVO)
    print(resposta_validada)
