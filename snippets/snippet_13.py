from sentence_transformers import SentenceTransformer
model = SentenceTransformer("all-MiniLM-L6-v2")

def answer_relevance(question, answer, llm, n=3):
    candidates = llm.generate(
        f"Generate {n} likely questions this answer responds to:\n{answer}"
    )
    q_emb = model.encode([question])
    c_emb = model.encode(candidates)
    return float((c_emb @ q_emb.T).mean())