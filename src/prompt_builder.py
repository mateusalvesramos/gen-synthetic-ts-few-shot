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
    quantidade_series: int = 1,
    formato_saida: str = "ts",
) -> str:
    if quantidade_series < 1:
        raise ValueError("quantidade_series precisa ser pelo menos 1.")
    if formato_saida not in {"ts", "json"}:
        raise ValueError("formato_saida deve ser 'ts' ou 'json'.")
    if formato_saida == "json" and quantidade_series != 1:
        raise ValueError("O formato JSON está disponível apenas para geração 1:1.")

    serie_alvo = amostras[classe_alvo][estrategia]
    if formato_saida == "json":
        valores_exemplo = ",".join(f"{valor:.4f}" for valor in serie_alvo)
        linha_exemplo = f'{{"values": [{valores_exemplo}]}}'
    else:
        linha_exemplo = serie_para_ts(serie_alvo, classe_alvo)

    desc = descricao_comportamental or info_dataset.get("classes_description")
    bloco_comportamento = f"Behavioral description of class \"{classe_alvo}\":\n{desc}\n" if desc else ""

    if formato_saida == "json":
        instrucao_geracao = (
            f'Generate ONE new, diverse synthetic time series for class "{classe_alvo}" '
            "following the behavior described above.\n"
            f'Return ONLY a JSON object with one property named "values", containing '
            f'exactly {comprimento} comma-separated numeric values. Do not include the '
            "class label, explanations, or markdown."
        )
    elif quantidade_series == 1:
        instrucao_geracao = (
            f'Generate ONE new, diverse synthetic time series for class "{classe_alvo}" '
            "following the behavior described above.\n"
            f"Return ONLY a single line with exactly {comprimento} comma-separated "
            f'values ending with ":{classe_alvo}". Do not write any explanation or header.'
        )
    else:
        instrucao_geracao = (
            f'Generate exactly {quantidade_series} new, diverse synthetic time series '
            f'for class "{classe_alvo}" following the behavior described above.\n'
            f"Return ONLY {quantidade_series} lines. Each line must contain exactly "
            f'{comprimento} comma-separated values ending with ":{classe_alvo}". '
            "Do not write numbering, explanations, or headers."
        )

    prompt = f"""Task: Generate synthetic univariate time series for a classification dataset.

Description of dataset: {info_dataset["description"]}
Number of classes: {info_dataset["num_classes"]}
Class names: {info_dataset["class_names"]}
Class distribution: {info_dataset["class_distribution"]}
Length: {comprimento}
{bloco_comportamento}

Few-shot examples:
{linha_exemplo}

Instruction: {instrucao_geracao}"""

    return prompt.strip()
