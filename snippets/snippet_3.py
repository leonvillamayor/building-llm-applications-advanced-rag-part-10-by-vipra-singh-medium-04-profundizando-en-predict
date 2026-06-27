# Configuración típica "production" para Q&A
response = llm.complete(
    prompt,
    temperature=0.2,
    top_p=0.9,
    top_k=40,
    max_tokens=600,
)