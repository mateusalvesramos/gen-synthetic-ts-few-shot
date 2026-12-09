import ollama

def chamar_ollama(
    prompt: str,
    classe_alvo: str,
    modelo: str,
    comprimento: int,
    temperatura: float = 0.7,
    quantidade_series: int = 1,
) -> str:
    if quantidade_series < 1:
        raise ValueError("quantidade_series precisa ser pelo menos 1.")

    num_predict = comprimento * 13 * quantidade_series
    num_ctx = max(4096, num_predict * 2 + 512)
    if quantidade_series == 1:
        formato_saida = "a single line"
    else:
        formato_saida = f"exactly {quantidade_series} lines"

    options = {
        "temperature": temperatura,
        "num_ctx": num_ctx,        # Janela de contexto total (entrada + saída)
        "num_predict": num_predict,  # Limite estimado de tokens de saída
        # "repeat_penalty": 1.15,
    }
    if quantidade_series == 1:
        options["stop"] = ["\n"]

    resposta = ollama.chat(
        model=modelo,
        messages=[
            {
                "role": "system",
                "content": (
                    f"You are a synthetic time series generator. Output ONLY {formato_saida} "
                    f"with comma-separated numbers ending with ':{classe_alvo}'. "
                    "Do not write explanations, numbering, markdown, or extra text."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        think=False,
        options=options,
    )
    return resposta["message"]["content"].strip()
