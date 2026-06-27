# RAG factual — respuestas ancladas al contexto
response = llm.complete(prompt, temperature=0.0, max_tokens=512)

# Resumen con algo de naturalidad
response = llm.complete(prompt, temperature=0.3, max_tokens=400)

# Generación exploratoria (raro en RAG, más en HyDE)
response = llm.complete(prompt, temperature=0.8, max_tokens=300)