import numpy as np
from pathlib import Path

from src.data_loader import carregar_dataset, extrair_amostras
from src.describer import gerar_descricoes_dataset
from src.prompt_builder import montar_prompt
from src.generator import gerar_serie_com_retentativas, salvar_arquivo_ts


# Raiz do projeto
BASE_DIR = Path(__file__).resolve().parent
gunpoint_dataset = BASE_DIR / "data" / "gunpoint" / "GunPoint_TRAIN.ts"


if __name__ == "__main__":

    COMPRIMENTO = 150
    CLASSE_ALVO = "1"
    MODELO = "qwen3.5:4b"

    X_train_GunPoint, y_train_GunPoint = carregar_dataset(str(gunpoint_dataset))

    info_gunpoint = {
        "description": "The time series represent the x-axis coordinates based on the centroid of the right hand of an actor and an actress, either drawing a gun or simply pointing with a finger, extracted from videos.",
        "num_classes": 2,
        "class_names": "1 (Gun-Draw) and 2 (Point)",
        "class_distribution": "24 class 1, 26 class 2",
    }

    amostras = extrair_amostras(X_train_GunPoint, y_train_GunPoint)

    # Etapa 2: Gera a descrição comportamental automática das classes
    # Usar median ou DBA, visto que random não é representativo e mean pode ser distorcido por outliers
    descricoes_classes = gerar_descricoes_dataset(amostras, estrategia="dba")
    print(f"[Describer] Descrição comportamental gerada para a classe {CLASSE_ALVO}:")
    print(f"  {descricoes_classes[CLASSE_ALVO]}\n")

    # Etapa 3: Monta o prompt incluindo a descrição comportamental automática
    prompt = montar_prompt(
        amostras=amostras,
        info_dataset=info_gunpoint,
        estrategia="dba",
        classe_alvo=CLASSE_ALVO,
        comprimento=COMPRIMENTO,
        descricao_comportamental=descricoes_classes[CLASSE_ALVO],
    )

    # print(f"few-shot aleatória:\n{amostras['1']['random']}\n")
    # print(f"few-shot média:\n{amostras['1']['mean']}\n")
    # print(f"few-shot mediana:\n{amostras['1']['median']}\n")
    print(f"few-shot DBA:\n{amostras['1']['dba']}\n")

    # Etapa 4: Geração com repeat-loop de até 3 tentativas
    serie_gerada, tentativas = gerar_serie_com_retentativas(
        prompt=prompt,
        classe_alvo=CLASSE_ALVO,
        modelo=MODELO,
        comprimento=COMPRIMENTO,
        max_tentativas=3,
    )

    print(f"\nResultado final: {serie_gerada}")
