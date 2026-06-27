def diagnose_predict(query, retrieved_chunks, response, trace):
    flags = []
    if not retrieved_chunks:
        flags.append("EMPTY_RETRIEVAL")
    if trace["prompt_tokens"] >= trace["model_limit"] * 0.95:
        flags.append("CONTEXT_NEAR_LIMIT")
    if trace["finish_reason"] == "length":
        flags.append("TRUNCATED_OUTPUT")
    if response and not any(c["id"] in response for c in retrieved_chunks):
        flags.append("POSSIBLE_NO_GROUNDING")
    return flags