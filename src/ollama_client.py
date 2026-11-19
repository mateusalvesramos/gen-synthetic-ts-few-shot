import ollama


def chamar_ollama(
    prompt: str,
    classe_alvo: str,
    modelo: str,
    comprimento: int,
    temperatura: float = 0.7,
) -> str:

    num_predict = comprimento * 10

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
            # "temperature": temperatura,
            "num_ctx": 4096,        # Janela de contexto total (entrada + saída)
            "num_predict": num_predict,  # Qntde tokens saída
            # "stop": ["\n"],
        },
    )
    return resposta["message"]["content"].strip()
