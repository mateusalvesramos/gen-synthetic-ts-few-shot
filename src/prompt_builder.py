def serie_para_ts(serie, classe):
    """
    Converte um array numpy de valores em uma linha no formato .ts:
    """
    valores = ",".join(f"{v:.4f}" for v in serie)
    return f"{valores}:{classe}"


def montar_prompt(
    amostras: dict,
    info_dataset: dict,
    estrategia: str,
    classe_alvo: str,
    comprimento: int,
    descricao_comportamental: str | None = None,
) -> str:

    serie_alvo = amostras[classe_alvo][estrategia]
    linha_exemplo = serie_para_ts(serie_alvo, classe_alvo)

    # Usa a descrição comportamental automática se fornecida, ou a descrição manual se existir
    desc = descricao_comportamental or info_dataset.get("classes_description")
    bloco_comportamento = f"Behavioral description of class \"{classe_alvo}\":\n{desc}\n" if desc else ""

    prompt = f"""Task: Generate a synthetic univariate time series for a classification dataset.

Description of dataset: {info_dataset["description"]}
Number of classes: {info_dataset["num_classes"]}
Class names: {info_dataset["class_names"]}
Class distribution: {info_dataset["class_distribution"]}
Length: {comprimento}
{bloco_comportamento}

Few-shot examples:
{linha_exemplo}

Instruction: Generate ONE new, diverse synthetic time series for class "{classe_alvo}" following the behavior described above.
Return ONLY a single line with exactly {comprimento} comma-separated values ending with ":{classe_alvo}". Do not write any explanation or header."""

    return prompt.strip()
