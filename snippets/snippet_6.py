import json

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "Responde SOLO JSON válido."},
        {"role": "user", "content": f"Contexto:\n{context}\n\nPregunta: {q}"},
    ],
    response_format={"type": "json_object"},
    temperature=0.0,
)
data = json.loads(response.choices[0].message.content)