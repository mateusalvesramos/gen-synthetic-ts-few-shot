import json
import time
import numpy as np
from pathlib import Path

from src.data_loader import carregar_dataset, extrair_amostras
from src.describer import gerar_descricoes_dataset
from src.prompt_builder import montar_prompt
from src.generator import (
    gerar_lote_com_retentativas,
    gerar_serie_com_retentativas,
    salvar_arquivo_ts,
)
from src.evaluation import avaliar_tstr_vs_trtr, registrar_resultados_csv

BASE_DIR = Path(__file__).resolve().parent
DATASETS_CONFIG_PATH = BASE_DIR / "configs" / "datasets.json"
METRICS_CSV_PATH = BASE_DIR / "outputs" / "metrics" / "results.csv"


if __name__ == "__main__":
    # Configurações do experimento
    NOME_DATASET = "GunPoint"
    with open(DATASETS_CONFIG_PATH, encoding="utf-8") as arquivo:
        datasets = json.load(arquivo)

    if NOME_DATASET not in datasets:
        raise ValueError(
            f"Dataset '{NOME_DATASET}' não encontrado em {DATASETS_CONFIG_PATH}. "
            f"Datasets disponíveis: {', '.join(datasets)}"
        )

    config_dataset = datasets[NOME_DATASET]
    TRAIN_PATH = BASE_DIR / config_dataset["train_path"]
    TEST_PATH = BASE_DIR / config_dataset["test_path"]

    MODELO = "llama3.2:1b"       # llama3.2:1b, qwen3.5:2b, gemma3:4b
    ESTRATEGIA = "dba"          # Opções: "random", "mean", "median", "dba"
    TEMPERATURA = 0.7
    SEED = 42
    MAX_TENTATIVAS = 3
    QTD_SERIES_POR_CLASSE = 2
    MODO_GERACAO = "1:1"  # Opções: "1:1" ou "1:N"
    TAMANHO_LOTE = 2      # Usado apenas no modo "1:N"

    if MODO_GERACAO not in {"1:1", "1:N"}:
        raise ValueError("MODO_GERACAO deve ser '1:1' ou '1:N'.")
    if TAMANHO_LOTE < 1:
        raise ValueError("TAMANHO_LOTE deve ser pelo menos 1.")

    sufixo_modo = "1to1" if MODO_GERACAO == "1:1" else f"1toN_batch{TAMANHO_LOTE}"
    OUTPUT_TS_PATH = (
        BASE_DIR / "outputs" / "synthetic"
        / f"{NOME_DATASET}_{sufixo_modo}_SYNTHETIC.ts"
    )

    X_train, y_train = carregar_dataset(str(TRAIN_PATH))
    comprimento = X_train.shape[2]

    classes_unicas, contagens_reais = np.unique(y_train, return_counts=True)
    classes = [str(c) for c in classes_unicas]
    info_dataset = {
        "description": config_dataset["description"],
        "num_classes": len(classes),
        "class_names": config_dataset.get("class_names", ", ".join(classes)),
        "class_distribution": ", ".join(
            f"{int(count)} class {label}"
            for label, count in zip(classes, contagens_reais)
        ),
    }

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

    # Gera cada classe em chamadas individuais ou em lotes, conforme a configuração.
    series_sinteticas = []
    total_chamadas = 0
    inicio_geracao = time.perf_counter()

    for classe_alvo in classes:
        qtd_alvo = metas_por_classe[classe_alvo]
        print(
            f"\n=== Gerando {qtd_alvo} séries para a Classe '{classe_alvo}' "
            f"({ESTRATEGIA}, {MODO_GERACAO}) ==="
        )

        if MODO_GERACAO == "1:1":
            for i in range(qtd_alvo):
                print(f"\n[Série {i + 1}/{qtd_alvo} | Classe {classe_alvo}]")

                if ESTRATEGIA == "random":
                    amostras_atual = extrair_amostras(
                        X_train,
                        y_train,
                        seed=SEED + total_chamadas + i,
                    )
                else:
                    amostras_atual = amostras

                prompt = montar_prompt(
                    amostras=amostras_atual,
                    info_dataset=info_dataset,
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
        else:
            restantes = qtd_alvo
            while restantes > 0:
                quantidade_lote = min(TAMANHO_LOTE, restantes)
                print(
                    f"\n[Lote | Classe {classe_alvo} | "
                    f"Solicitadas: {quantidade_lote}]"
                )

                # Com a estratégia random, cada lote recebe um protótipo sorteado.
                if ESTRATEGIA == "random":
                    amostras_atual = extrair_amostras(
                        X_train,
                        y_train,
                        seed=SEED + total_chamadas,
                    )
                else:
                    amostras_atual = amostras

                def criar_prompt(quantidade_series: int) -> str:
                    return montar_prompt(
                        amostras=amostras_atual,
                        info_dataset=info_dataset,
                        estrategia=ESTRATEGIA,
                        classe_alvo=classe_alvo,
                        comprimento=comprimento,
                        descricao_comportamental=descricoes_classes[classe_alvo],
                        quantidade_series=quantidade_series,
                    )

                lote_gerado, chamadas = gerar_lote_com_retentativas(
                    criar_prompt=criar_prompt,
                    classe_alvo=classe_alvo,
                    modelo=MODELO,
                    comprimento=comprimento,
                    quantidade_series=quantidade_lote,
                    max_tentativas=MAX_TENTATIVAS,
                    temperatura=TEMPERATURA,
                )
                total_chamadas += chamadas
                series_sinteticas.extend(lote_gerado)
                restantes -= len(lote_gerado)

                if not lote_gerado:
                    print(
                        f"[Aviso] Nenhuma série válida para a classe {classe_alvo}; "
                        "interrompendo as tentativas desta classe."
                    )
                    break

    tempo_total = time.perf_counter() - inicio_geracao
    series_solicitadas = sum(metas_por_classe.values())
    series_validas = len(series_sinteticas)
    series_falhas = series_solicitadas - series_validas
    taxa_sucesso = (
        series_validas / series_solicitadas * 100
        if series_solicitadas > 0
        else 0.0
    )
    classes_geradas = {
        serie.rsplit(":", maxsplit=1)[1]
        for serie in series_sinteticas
    }
    classes_sem_series = sorted(set(classes) - classes_geradas)

    if series_sinteticas:
        salvar_arquivo_ts(
            caminho_saida=OUTPUT_TS_PATH,
            series=series_sinteticas,
            nome_dataset=f"{NOME_DATASET}_SYNTHETIC",
            comprimento=comprimento,
            classes=classes,
        )

    metricas = {
        "acc_trtr": None,
        "acc_tstr": None,
        "diferenca_tstr_trtr": None,
        "qtd_treino_real": len(y_train),
        "qtd_treino_sintetico": series_validas,
        "qtd_teste_real": None,
    }
    if not series_sinteticas:
        status_execucao = "failed_no_valid_series"
        status_avaliacao = "skipped_no_valid_series"
    elif classes_sem_series:
        status_execucao = "partial_missing_class"
        status_avaliacao = "skipped_missing_class"
    else:
        metricas = avaliar_tstr_vs_trtr(
            caminho_train_real=TRAIN_PATH,
            caminho_train_sintetico=OUTPUT_TS_PATH,
            caminho_test_real=TEST_PATH,
            n_kernels=500,
            seed=SEED,
        )
        status_execucao = "completed" if series_falhas == 0 else "partial"
        status_avaliacao = "completed"

    registrar_resultados_csv(
        caminho_csv=METRICS_CSV_PATH,
        registro={
            "dataset": NOME_DATASET,
            "modelo": MODELO,
            "estrategia": ESTRATEGIA,
            "modo_geracao": MODO_GERACAO,
            "tamanho_lote": TAMANHO_LOTE if MODO_GERACAO == "1:N" else 1,
            "temperatura": TEMPERATURA,
            "seed": SEED,
            "series_solicitadas": series_solicitadas,
            "series_validas": series_validas,
            "series_falhas": series_falhas,
            "taxa_sucesso_pct": round(taxa_sucesso, 2),
            "total_chamadas_llm": total_chamadas,
            "tempo_geracao_seg": round(tempo_total, 2),
            "status_execucao": status_execucao,
            "status_avaliacao": status_avaliacao,
            **metricas,
        },
    )

    if not series_sinteticas:
        raise RuntimeError(
            "Nenhuma série válida foi gerada; o resultado da execução foi registrado."
        )
    if classes_sem_series:
        raise RuntimeError(
            "Avaliação cancelada: nenhuma série válida foi gerada para a(s) "
            f"classe(s) {', '.join(classes_sem_series)}. "
            f"O conjunto parcial e as métricas foram registrados em {OUTPUT_TS_PATH} "
            f"e {METRICS_CSV_PATH}."
        )
