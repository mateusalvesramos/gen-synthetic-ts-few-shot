import csv
from datetime import datetime
from pathlib import Path
from aeon.datasets import load_from_ts_file
from aeon.classification.convolution_based import MiniRocketClassifier
from sklearn.metrics import accuracy_score


def avaliar_tstr_vs_trtr(
    caminho_train_real: str | Path,
    caminho_train_sintetico: str | Path,
    caminho_test_real: str | Path,
    n_kernels: int = 500,
    seed: int = 42,
) -> dict:

    # 1. Carrega os três conjuntos no formato (N, canais, L) esperado pelo aeon
    X_real_train, y_real_train = load_from_ts_file(str(caminho_train_real))
    X_sint_train, y_sint_train = load_from_ts_file(str(caminho_train_sintetico))
    X_real_test, y_real_test = load_from_ts_file(str(caminho_test_real))

    # 2. Cenário TRTR (Train on Real, Test on Real)
    clf_real = MiniRocketClassifier(n_kernels=n_kernels, random_state=seed)
    clf_real.fit(X_real_train, y_real_train)
    pred_real = clf_real.predict(X_real_test)
    acc_trtr = float(accuracy_score(y_real_test, pred_real))

    # 3. Cenário TSTR (Train on Synthetic, Test on Real)
    clf_sint = MiniRocketClassifier(n_kernels=n_kernels, random_state=seed)
    clf_sint.fit(X_sint_train, y_sint_train)
    pred_sint = clf_sint.predict(X_real_test)
    acc_tstr = float(accuracy_score(y_real_test, pred_sint))

    diferenca = acc_tstr - acc_trtr

    print("\n" + "=" * 55)
    print("RESULTADOS DA AVALIAÇÃO (MiniRocket)")
    print("=" * 55)
    print(f"Instâncias de treino -> Real: {len(y_real_train)} | Sintético: {len(y_sint_train)}")
    print(f"Instâncias de teste  -> Real: {len(y_real_test)}")
    print(f"Acurácia TRTR (Treino Real)     : {acc_trtr:.4f} ({acc_trtr * 100:.2f}%)")
    print(f"Acurácia TSTR (Treino Sintético): {acc_tstr:.4f} ({acc_tstr * 100:.2f}%)")
    print(f"Diferença (TSTR - TRTR)         : {diferenca:+.4f}")
    print("=" * 55 + "\n")

    return {
        "acc_trtr": round(acc_trtr, 4),
        "acc_tstr": round(acc_tstr, 4),
        "diferenca_tstr_trtr": round(diferenca, 4),
        "qtd_treino_real": len(y_real_train),
        "qtd_treino_sintetico": len(y_sint_train),
        "qtd_teste_real": len(y_real_test),
    }


def registrar_resultados_csv(caminho_csv: Path, registro: dict):
    """
    Registra resultados e amplia o cabeçalho se novos campos forem adicionados.
    """
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)
    registro_com_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        **registro,
    }

    campos_existentes = []
    linhas_existentes = []
    if caminho_csv.exists() and caminho_csv.stat().st_size > 0:
        with open(caminho_csv, mode="r", newline="", encoding="utf-8") as f:
            leitor = csv.DictReader(f)
            campos_existentes = leitor.fieldnames or []
            linhas_existentes = list(leitor)

    fieldnames = list(dict.fromkeys([*campos_existentes, *registro_com_data.keys()]))
    if campos_existentes and fieldnames != campos_existentes:
        caminho_temporario = caminho_csv.with_suffix(caminho_csv.suffix + ".tmp")
        try:
            with open(caminho_temporario, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(linhas_existentes)
            caminho_temporario.replace(caminho_csv)
        finally:
            if caminho_temporario.exists():
                caminho_temporario.unlink()

    with open(caminho_csv, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not campos_existentes:
            writer.writeheader()
        writer.writerow(registro_com_data)

    print(f"[Métricas] Resultados registrados em: {caminho_csv}")
