import time
import numpy as np
from pathlib import Path

from src.data_loader import carregar_dataset, extrair_amostras
from src.describer import gerar_descricoes_dataset
from src.prompt_builder import montar_prompt
from src.generator import gerar_serie_com_retentativas, salvar_arquivo_ts
from src.evaluation import avaliar_tstr_vs_trtr, registrar_resultados_csv

# Caminhos do projeto
BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "data" / "gunpoint" / "GunPoint_TRAIN.ts"
TEST_PATH = BASE_DIR / "data" / "gunpoint" / "GunPoint_TEST.ts"
OUTPUT_TS_PATH = BASE_DIR / "outputs" / "synthetic" / "GunPoint_SYNTHETIC.ts"
METRICS_CSV_PATH = BASE_DIR / "outputs" / "metrics" / "results.csv"


if __name__ == "__main__":
    # Configurações do experimento
    NOME_DATASET = "GunPoint"
    MODELO = "gemma3:4b"       # llama3.2:1b, qwen3.5:2b, gemma3:4b
    ESTRATEGIA = "dba"          # Opções: "random", "mean", "median", "dba"
    TEMPERATURA = 0.7
    SEED = 42
    MAX_TENTATIVAS = 3
    QTD_SERIES_POR_CLASSE = 3

    info_gunpoint = {
        "description": "The time series represent the x-axis coordinates based on the centroid of the right hand of an actor and an actress, either drawing a gun or simply pointing with a finger, extracted from videos.",
        "num_classes": 2,
        "class_names": "1 (Gun-Draw) and 2 (Point)",
        "class_distribution": "24 class 1, 26 class 2",
    }

    X_train, y_train = carregar_dataset(str(TRAIN_PATH))
    comprimento = X_train.shape[2]

    classes_unicas, contagens_reais = np.unique(y_train, return_counts=True)
    classes = [str(c) for c in classes_unicas]

    if QTD_SERIES_POR_CLASSE is not None:
        metas_por_classe = {cls: QTD_SERIES_POR_CLASSE for cls in classes}
    else:
        metas_por_classe = {str(cls): int(qtd) for cls, qtd in zip(classes, contagens_reais)}

    amostras = extrair_amostras(X_train, y_train, seed=SEED)

    # Descrição comportamental automática das classes
    descricoes_classes = gerar_descricoes_dataset(amostras, estrategia="dba")

    print("\n--- Descrições Comportamentais Geradas ---")
    for cls in classes:
        print(f"Classe '{cls}': {descricoes_classes[cls]}")
    print("-" * 42)

    # Montagem do prompt e geração série a série para cada classe
    series_sinteticas = []
    total_chamadas = 0
    inicio_geracao = time.perf_counter()

    for classe_alvo in classes:
        qtd_alvo = metas_por_classe[classe_alvo]
        print(f"\n=== Gerando {qtd_alvo} séries para a Classe '{classe_alvo}' ({ESTRATEGIA}) ===")

        for i in range(qtd_alvo):
            print(f"\n[Série {i + 1}/{qtd_alvo} | Classe {classe_alvo}]")

            # Na estratégia 'random', sorteia uma amostra diferente a cada série gerada
            if ESTRATEGIA == "random":
                amostras_atual = extrair_amostras(X_train, y_train, seed=SEED + total_chamadas + i)
            else:
                amostras_atual = amostras

            prompt = montar_prompt(
                amostras=amostras_atual,
                info_dataset=info_gunpoint,
                estrategia=ESTRATEGIA,
                classe_alvo=classe_alvo,
                comprimento=comprimento,
                descricao_comportamental=descricoes_classes[classe_alvo],
            )

            serie_gerada, tentativas = gerar_serie_com_retentativas(
                prompt=prompt,
                classe_alvo=classe_alvo,
                modelo=MODELO,
                comprimento=comprimento,
                max_tentativas=MAX_TENTATIVAS,
                temperatura=TEMPERATURA,
            )
            total_chamadas += tentativas

            if serie_gerada is not None:
                series_sinteticas.append(serie_gerada)

    tempo_total = time.perf_counter() - inicio_geracao

    if not series_sinteticas:
        raise RuntimeError("Nenhuma série válida foi gerada!")

    # Salva todas as séries válidas no arquivo .ts final
    salvar_arquivo_ts(
        caminho_saida=OUTPUT_TS_PATH,
        series=series_sinteticas,
        nome_dataset=f"{NOME_DATASET}_SYNTHETIC",
        comprimento=comprimento,
        classes=classes,
    )

    # Etapa 5: Avaliação científica TSTR vs. TRTR com MiniRocket
    metricas = avaliar_tstr_vs_trtr(
        caminho_train_real=TRAIN_PATH,
        caminho_train_sintetico=OUTPUT_TS_PATH,
        caminho_test_real=TEST_PATH,
        n_kernels=500,
        seed=SEED,
    )

    # taxa_sucesso = (len(series_sinteticas) / total_chamadas) * 100 if total_chamadas > 0 else 0.0

    registrar_resultados_csv(
        caminho_csv=METRICS_CSV_PATH,
        registro={
            "dataset": NOME_DATASET,
            "modelo": MODELO,
            "estrategia": ESTRATEGIA,
            "temperatura": TEMPERATURA,
            "seed": SEED,
            "series_validas": len(series_sinteticas),
            "total_chamadas_llm": total_chamadas,
            # "taxa_sucesso_pct": round(taxa_sucesso, 2),
            "tempo_geracao_seg": round(tempo_total, 2),
            **metricas,
        },
    )
