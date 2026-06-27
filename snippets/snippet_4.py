response = llm.complete(
    prompt,
    temperature=0.2,
    repetition_penalty=1.1,
    max_tokens=600,
)