from llama_index.core import Settings
from llama_index.core.callbacks import CallbackManager, LlamaDebugHandler

# Habilitar streaming en el LLM subyacente
Settings.llm.streaming = True

query_engine = index.as_query_engine(streaming=True, similarity_top_k=4)
streaming_response = query_engine.query("Resume el capítulo de pre-retrieval.")

# Itera tokens según se generan
for token in streaming_response.response_gen:
    print(token, end="", flush=True)