from typing import Any

import ollama


def chamar_ollama(
    prompt: str,
    classe_alvo: str,
    modelo: str,
    comprimento: int,
    temperatura: float = 0.7,
    quantidade_series: int = 1,
    schema_json: dict[str, Any] | None = None,
) -> str:
    if quantidade_series < 1:
        raise ValueError("quantidade_series precisa ser pelo menos 1.")

    num_predict = comprimento * 13 * quantidade_series
    num_ctx = max(4096, num_predict * 2 + 512)
    if schema_json is not None:
        formato_saida = "um objeto JSON que segue o esquema fornecido"
    elif quantidade_series == 1:
        formato_saida = "uma única linha"
    else:
        formato_saida = f"exactly {quantidade_series} lines"

    options = {
        "temperature": temperatura,
        "num_ctx": num_ctx,        # Janela de contexto total (entrada + saída)
        "num_predict": num_predict,  # Limite estimado de tokens de saída
        # "repeat_penalty": 1.15,
    }
    if quantidade_series == 1 and schema_json is None:
        options["stop"] = ["\n"]

    if schema_json is not None:
        system_prompt = (
            f"You are a synthetic time series generator. Output ONLY {formato_saida}. "
            "Do not write explanations, numbering, markdown, or extra text."
        )
    else:
        system_prompt = (
            f"You are a synthetic time series generator. Output ONLY {formato_saida} "
            f"with comma-separated numbers ending with ':{classe_alvo}'. "
            "Do not write explanations, numbering, markdown, or extra text."
        )

    resposta = ollama.chat(
        model=modelo,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        think=False,
        options=options,
        format=schema_json,
    )
    return resposta["message"]["content"].strip()
