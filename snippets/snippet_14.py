"""
Smoke-test de Faithfulness para un pipeline RAG.
Episodio 4 — "Profundizando en Predict"
Curso: Building LLM Applications: Advanced RAG (Part 10) — Vipra Singh

Idea: antes de invertir en un eval suite completo (Episodio 5),
comprueba si la respuesta se "sostiene" sobre el contexto recuperado.
Estrategia:
  1) Extraer "claims" atómicos de la respuesta con el LLM.
  2) Para cada claim, pedir al LLM un veredicto binario + cita.
  3) Score = claims_soportados / total_claims.

Requiere:
  pip install openai pydantic
  export OPENAI_API_KEY=...
"""

from __future__ import annotations

import os
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# 1. Esquemas de salida estructurada (evitan parseos frágiles de JSON)
# ---------------------------------------------------------------------------

class ClaimList(BaseModel):
    """Lista de afirmaciones atómicas extraídas de la respuesta."""
    claims: list[str] = Field(
        description="Afirmaciones simples, una por elemento, sin ambigüedad."
    )


class ClaimVerdict(BaseModel):
    """Veredicto de un claim contra el contexto."""
    supported: Literal["yes", "no"]
    quote: str = Field(
        default="",
        description="Fragmento literal del contexto que sostiene (o no) el claim.",
    )


# ---------------------------------------------------------------------------
# 2. Funciones núcleo
# ---------------------------------------------------------------------------

def _client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Define OPENAI_API_KEY en tu entorno antes de ejecutar el smoke-test."
        )
    return OpenAI(api_key=api_key)


def extract_claims(answer: str, model: str = "gpt-4o-mini") -> list[str]:
    """Pide al LLM que rompa la respuesta en claims verificables."""
    client = _client()
    prompt = (
        "Descompón la siguiente respuesta en afirmaciones (claims) atómicas, "
        "cada una comprobable de forma independiente contra un contexto.\n"
        "Responde SOLO con JSON válido con la forma {\"claims\": [..]}.\n\n"
        f"RESPUESTA:\n{answer}"
    )
    # Usamos JSON mode para garantizar parseo limpio.
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    raw = resp.choices[0].message.content or "{}"
    return ClaimList.model_validate_json(raw).claims


def verify_claim(claim: str, context: str, model: str = "gpt-4o-mini") -> ClaimVerdict:
    """Pregunta al LLM si el claim está sostenido por el contexto."""
    client = _client()
    prompt = (
        "Dado el CONTEXTO y un CLAIM, decide si el claim está soportado.\n"
        "Responde SOLO JSON: {\"supported\": \"yes\"|\"no\", "
        "\"quote\": \"<fragmento literal o vacío>\"}.\n\n"
        f"CONTEXTO:\n{context}\n\nCLAIM:\n{claim}"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    return ClaimVerdict.model_validate_json(resp.choices[0].message.content or "{}")


def quick_faithfulness_check(
    question: str,
    answer: str,
    context: str,
    model: str = "gpt-4o-mini",
) -> dict:
    """
    Devuelve un dict con:
      - score: float en [0,1]
      - total_claims: int
      - unsupported: list[str] con los claims no sostenidos (para inspección)
    """
    del question  # no se usa aquí, se reserva para checks de relevancia (Ep. 5)
    claims = extract_claims(answer, model=model)
    if not claims:
        return {"score": 1.0, "total_claims": 0, "unsupported": []}

    supported, unsupported = 0, []
    for c in claims:
        verdict = verify_claim(c, context, model=model)
        if verdict.supported == "yes":
            supported += 1
        else:
            unsupported.append(c)

    return {
        "score": round(supported / len(claims), 3),
        "total_claims": len(claims),
        "unsupported": unsupported,
    }


# ---------------------------------------------------------------------------
# 3. Demo (ejecutable en notebook)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    context = (
        "El Telescopio Espacial James Webb fue lanzado el 25 de diciembre de 2021 "
        "desde el puerto espacial de Kourou, en la Guayana Francesa, a bordo de "
        "un cohete Ariane 5."
    )
    answer = (
        "El James Webb se lanzó el 25 de diciembre de 2021 desde Kourou, en la "
        "Guayana Francesa, a bordo de un Ariane 5. Es el telescopio más caro "
        "de la historia."
    )

    result = quick_faithfulness_check(
        question="¿Cuándo y desde dónde se lanzó el JWST?",
        answer=answer,
        context=context,
    )
    print(result)
    # Esperado: score < 1.0 porque "telescopio más caro" no está en el contexto.