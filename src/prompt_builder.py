def serie_para_ts(serie, classe):
    """
    Converte um array numpy de valores em uma linha no formato .ts:
    """
    valores = ",".join(f"{v:.4f}" for v in serie)
    return f"{valores}:{classe}"


def montar_prompt(amostras, info_dataset, estrategia, classe_alvo, comprimento):
    serie_alvo = amostras[classe_alvo][estrategia]

    linha_exemplo = serie_para_ts(serie_alvo, classe_alvo)

    prompt = f"""Task: Generate a synthetic univariate time series for a classification dataset.

Description of dataset: {info_dataset["description"]}
Number of classes: {info_dataset["num_classes"]}
Class names: {info_dataset["class_names"]}
Class distribution: {info_dataset["class_distribution"]}
Description of the classes: {info_dataset["classes_description"]}
Length: {comprimento}

Few-shot examples:
{linha_exemplo}

Instruction: Generate ONE new, diverse synthetic time series for class "{classe_alvo}" following the behavior described above.
Return ONLY a single line with exactly {comprimento} comma-separated values ending with ":{classe_alvo}". Do not write any explanation or header."""

    return prompt
