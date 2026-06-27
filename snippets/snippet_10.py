from llama_index.core.memory import ChatMemoryBuffer

memory = ChatMemoryBuffer.from_defaults(token_limit=3000)
chat_engine = index.as_chat_engine(
    chat_mode="condense_question",
    memory=memory,
    similarity_top_k=4,
)

# Turno 1
r1 = chat_engine.chat("¿Qué es HyDE?")

# Turno 2 — referencia implícita al turno previo
r2 = chat_engine.chat("¿Y cómo se compara con query2doc?")