# Pseudocódigo del bucle generativo dentro de un LLM decoder-only
prompt_tokens = tokenizer.encode(system + "\n" + context + "\n" + query)
generated = list(prompt_tokens)
for _ in range(max_new_tokens):
    logits = model.forward(generated)            # auto-atención causal
    next_id = sampler.sample(logits[-1])         # top-p / temperatura
    if next_id == tokenizer.eos_id: break
    generated.append(next_id)
answer = tokenizer.decode(generated[len(prompt_tokens):])