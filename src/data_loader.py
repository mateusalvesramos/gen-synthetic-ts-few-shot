import numpy as np
from aeon.datasets import load_from_ts_file
from tslearn.barycenters import dtw_barycenter_averaging


def carregar_dataset(caminho: str):
    """
    Carrega um arquivo .ts via aeon.
    """
    X, y = load_from_ts_file(caminho)

    # Arredonda para 4 casas decimais
    # X = np.round(X, 4)

    return X, y


def extrair_amostras(X, y, seed=42):
    rng = np.random.default_rng(seed)
    amostras = {}

    for classe in np.unique(y):
        X_classe = X[y == classe][:, 0, :]

        amostras[classe] = {
            "random" : X_classe[rng.integers(len(X_classe))],
            "mean": np.mean(X_classe, axis=0),
            "median" : np.median(X_classe, axis=0),
            # DBA espera shape 3d (N, L, 1), por isso adicionamos e removemos a última dimensão
            "dba"    : dtw_barycenter_averaging(X_classe[:, :, np.newaxis])[:, 0],
        }

    return amostras
