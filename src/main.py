import numpy as np
import ollama
from tslearn.barycenters import dtw_barycenter_averaging
from aeon.datasets import load_from_ts_file

import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
gunpoint_dataset = BASE_DIR / "data" / "gunpoint" / "GunPoint_TRAIN.ts"

def extrair_amostras(X, y, seed=42):
    rng = np.random.default_rng(seed)
    amostras = {}

    for classe in np.unique(y):
        # Seleciona séries da classe iterada atualmente
        X_classe = X[y == classe][:, 0, :] # Estamos lidando com séries univariadas

        amostras[classe] = {
            "random": X_classe[rng.integers(len(X_classe))],
            "average": np.mean(X_classe, axis=0),
            "median": np.median(X_classe, axis=0),
            "dba": dtw_barycenter_averaging(
                X_classe[:, :, np.newaxis]
            )[:, 0]
        }

    return amostras

def serie_para_ts(serie, classe):
    valores = ",".join(f"{v:.4f}" for v in serie)
    return f"{valores}:{classe}"

def montar_prompt(amostras, info_dataset, estrategia, classe_alvo, comprimento):
    serie_alvo = amostras[classe_alvo][estrategia]

    linha_exemplo = serie_para_ts(serie_alvo, classe_alvo)

    # add after: Description of the classes: {info_dataset["class_descriptions"]} 
    prompt = f"""Task: Generate a synthetic univariate time series for a classification dataset.

Description of dataset: {info_dataset["description"]}
Number of classes: {info_dataset["num_classes"]}
Class names: {info_dataset["class_names"]}
Class distribution: {info_dataset["class_distribution"]}
Length: {comprimento}

Few-shot examples:
{linha_exemplo}

Instruction: Generate ONE new, diverse synthetic time series for class "{classe_alvo}" following the behavior described above.
Return ONLY a single line with exactly {comprimento} comma-separated values ending with ":{classe_alvo}". Do not write any explanation or header."""
    
    return prompt

def chamar_ollama(
    prompt: str, classe_alvo: str, modelo: str, temperatura: float = 0.7) -> str:
    
    resposta = ollama.chat(
        model=modelo,
        messages=[
            {
                "role": "system",
                "content": (
                    f"You are a synthetic time series generator. Output ONLY a single line "
                    f"with comma-separated numbers ending with ':{classe_alvo}'. "
                    f"Do not write explanations, markdown, or extra text."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        options={
            "temperature": temperatura,
            "num_ctx": 4096, # Janela de contexto (entrada + saída)
            "num_predict": 2048, # Limite de geracão de tokens (saída)
            # "stop": ["\n"],
        },
    )
    return resposta["message"]["content"].strip()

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

    X_train_GunPoint, y_train_GunPoint = load_from_ts_file(str(gunpoint_dataset))

    info_gunpoint = {
    "description": "The time series represent the x-axis coordinates based on the centroid of the right hand of an actor and an actress, either drawing a gun or simply pointing with a finger, extracted from videos.",
    "num_classes": 2,
    "class_names": "1 (Gun-Draw) and 2 (Point)",
    "class_distribution": "24 class 1, 26 class 2",
    # "class_descriptions": (
    #     "Class 1 is a smooth curve (low complexity) that starts flat near the baseline, "
    #     "rises sharply to a wide plateau in the middle, and drops smoothly at the end. "
    #     "Class 2 has slightly more oscillations (higher complexity) with small bumps before "
    #     "a narrower peak in the middle."
    # ),
}

    amostras = extrair_amostras(X_train_GunPoint, y_train_GunPoint)
    prompt = montar_prompt(
        amostras=amostras,
        info_dataset=info_gunpoint,
        estrategia="dba",
        classe_alvo="1",
        comprimento=150,
    )

    print(f"few-shot DBA:\n{amostras["1"]["dba"]}")
    resposta = chamar_ollama(prompt, classe_alvo="1", modelo="gemma3:4b", temperatura=0.7)
    resposta_validada = validar_resposta(resposta, 150, "1")
    print(resposta_validada)