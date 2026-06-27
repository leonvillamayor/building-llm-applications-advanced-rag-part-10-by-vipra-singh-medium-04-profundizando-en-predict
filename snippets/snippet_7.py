"""
Episodio 4 — Profundizando en Predict
Estrategias de decodificación y parámetros que controlan la predicción en un pipeline RAG.

Idea: el retrieval decide QUÉ información entra al prompt; la decodificación decide
CÓMO el LLM la convierte en respuesta. Misma entrada + distintos parámetros => salida
distinta. Aquí lo demostramos de forma reproducible sobre CPU.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Iterable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


# ---------------------------------------------------------------------------
# 1. Contexto RAG simulado (chunks que el retriever habría devuelto)
# ---------------------------------------------------------------------------
RETRIEVED_CHUNKS: list[str] = [
    (
        "RAG (Retrieval-Augmented Generation) combines a retriever that fetches "
        "relevant documents with a generator (LLM) that conditions its answer on them."
    ),
    (
        "Decoding strategies — greedy, beam, top-k, top-p, temperature — control "
        "the trade-off between determinism and diversity in the generated text."
    ),
    (
        "Lower temperature (e.g. 0.2) makes outputs more focused and repetitive; "
        "higher temperature (e.g. 1.0) makes them more creative but also riskier."
    ),
]


def build_prompt(question: str, chunks: Iterable[str]) -> str:
    """Ensambla el prompt inyectando los chunks como contexto (formato naive)."""
    context = "\n\n".join(f"[Chunk {i + 1}] {c}" for i, c in enumerate(chunks))
    return (
        "Use the context below to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


# ---------------------------------------------------------------------------
# 2. Parámetros de generación: dataclass para comparar configuraciones
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DecodingProfile:
    name: str
    do_sample: bool
    temperature: float
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float = 1.0
    num_beams: int = 1
    max_new_tokens: int = 60


PROFILES: dict[str, DecodingProfile] = {
    "greedy": DecodingProfile(
        name="greedy",
        do_sample=False,
        temperature=1.0,           # ignorado en greedy
        num_beams=1,
    ),
    "beam_4": DecodingProfile(
        name="beam_4",
        do_sample=False,
        temperature=1.0,
        num_beams=4,
        repetition_penalty=1.1,
    ),
    "temp_low": DecodingProfile(
        name="temp_low (T=0.2)",
        do_sample=True,
        temperature=0.2,
        top_p=None,
        top_k=None,
    ),
    "temp_high": DecodingProfile(
        name="temp_high (T=1.0)",
        do_sample=True,
        temperature=1.0,
        top_p=None,
        top_k=None,
    ),
    "nucleus": DecodingProfile(
        name="nucleus (p=0.9, T=0.7)",
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        top_k=None,
    ),
    "top_k_50": DecodingProfile(
        name="top_k_50 (T=0.8)",
        do_sample=True,
        temperature=0.8,
        top_p=None,
        top_k=50,
        repetition_penalty=1.05,
    ),
}


# ---------------------------------------------------------------------------
# 3. Wrapper de generación desacoplado del backend (transformers hoy)
# ---------------------------------------------------------------------------
class Decoder:
    """Encapsula tokenizer + modelo causal para generar con un perfil dado."""

    def __init__(self, model_id: str | None = None) -> None:
        # Modelo por defecto: pequeño y ejecutable en CPU.
        # Override por env: RAG_DECODER_MODEL
        self.model_id = model_id or os.getenv("RAG_DECODER_MODEL", "sshleifer/tiny-gpt2")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(self.model_id)
        self.model.eval()

    @torch.inference_mode()
    def generate(self, prompt: str, profile: DecodingProfile) -> tuple[str, float]:
        inputs = self.tokenizer(prompt, return_tensors="pt")

        cfg = GenerationConfig(
            do_sample=profile.do_sample,
            temperature=profile.temperature,
            top_p=profile.top_p,
            top_k=profile.top_k,
            num_beams=profile.num_beams,
            repetition_penalty=profile.repetition_penalty,
            max_new_tokens=profile.max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        start = time.perf_counter()
        out_ids = self.model.generate(**inputs, generation_config=cfg)
        elapsed = time.perf_counter() - start

        # .generate() devuelve la secuencia completa; recortamos el prompt
        new_tokens = out_ids[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text, elapsed


# ---------------------------------------------------------------------------
# 4. Comparativa cualitativa: mismo prompt, distintos perfiles
# ---------------------------------------------------------------------------
def run_comparison() -> None:
    question = "What is RAG and how do decoding strategies affect the answer?"
    prompt = build_prompt(question, RETRIEVED_CHUNKS)

    decoder = Decoder()

    print("=" * 78)
    print(f"Prompt (truncated): {prompt[:120]}...")
    print("=" * 78)

    for name, profile in PROFILES.items():
        try:
            text, elapsed = decoder.generate(prompt, profile)
        except Exception as exc:  # noqa: BLE001
            print(f"[{profile.name}] ERROR: {exc}")
            continue

        snippet = text.replace("\n", " ")[:140]
        print(
            f"[{profile.name:30s}] "
            f"{elapsed:5.2f}s | {snippet}"
        )


# ---------------------------------------------------------------------------
# 5. Recomendaciones prácticas (cheat-sheet inline)
# ---------------------------------------------------------------------------
DECODING_GUIDE: dict[str, str] = {
    "greedy / beam (num_beams>1)":
        "Respuestas deterministas, buenas para FAQs y respuestas factuales.",
    "temperature baja (0.1–0.3)":
        "Reduce alucinaciones; recomendado en RAG con contexto denso.",
    "temperature alta (0.8–1.2)":
        "Más creatividad; útil para brainstorming, NO para producción factual.",
    "top_p (nucleus) 0.9–0.95":
        "Filtra tokens improbables dinámicamente; combina bien con T=0.7.",
    "top_k 40–50":
        "Filtro duro al vocabulario; estable pero puede cortar opciones válidas.",
    "repetition_penalty 1.05–1.2":
        "Combate repeticiones en respuestas largas; >1.3 degrada coherencia.",
}


if __name__ == "__main__":
    print("\nDecoding cheat-sheet:")
    for k, v in DECODING_GUIDE.items():
        print(f"  • {k}: {v}")
    print()
    run_comparison()