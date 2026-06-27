from llama_index.core import VectorStoreIndex, SimpleDirectoryReader

documents = SimpleDirectoryReader("data").load_data()
index = VectorStoreIndex.from_documents(documents)

query_engine = index.as_query_engine(similarity_top_k=4)
response = query_engine.query("¿Qué técnicas de re-ranking se usan en Advanced RAG?")

print(str(response))
print(f"Fuentes usadas: {len(response.source_nodes)}")