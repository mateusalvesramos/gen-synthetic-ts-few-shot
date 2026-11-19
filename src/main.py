import numpy as np
from pathlib import Path

from src.data_loader import carregar_dataset, extrair_amostras
from src.prompt_builder import montar_prompt
from src.generator import gerar_serie_com_retentativas


BASE_DIR = Path(__file__).resolve().parent.parent
gunpoint_dataset = BASE_DIR / "data" / "gunpoint" / "GunPoint_TRAIN.ts"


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

    # print(f"few-shot série aleatória:\n{amostras['1']['random']}")
    # print(f"few-shot média das séries:\n{amostras['1']['mean']}")
    # print(f"few-shot mediana das séries:\n{amostras['1']['median']}")
    print(f"few-shot DBA:\n{amostras['1']['dba']}")

    # Geração com repeat-loop de até 3 tentativas
    serie_gerada, tentativas = gerar_serie_com_retentativas(
        prompt=prompt,
        classe_alvo=CLASSE_ALVO,
        modelo=MODELO,
        comprimento=COMPRIMENTO,
        max_tentativas=3,
    )

    print(f"\nResultado final: {serie_gerada}")
