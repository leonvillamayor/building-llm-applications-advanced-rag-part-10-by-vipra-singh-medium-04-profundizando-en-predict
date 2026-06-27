def quick_faithfulness(context_chunks, answer, llm):
    prompt = f"""
    Context: {context_chunks}
    Answer: {answer}
    Extract each factual claim in the answer and label it as
    SUPPORTED / PARTIAL / NOT_SUPPORTED against the context.
    """
    return llm.complete(prompt)