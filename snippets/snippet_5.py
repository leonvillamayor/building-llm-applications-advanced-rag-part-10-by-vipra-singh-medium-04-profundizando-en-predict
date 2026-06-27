response = llm.complete(
    prompt,
    stop=["\n\nPregunta:", "```FIN```"],
    max_tokens=500,
)