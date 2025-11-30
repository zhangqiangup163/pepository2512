from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
from openai import OpenAI

from pipeline import (
    EmbeddingBackend,
    LLMBackend,
    LLMClassificationResult,
    QuestionPart,
    SyllabusChunk,
)
from secret import open_ai_key


# =========================
# OpenAI BACKENDS
# =========================

class OpenAIEmbeddingBackend(EmbeddingBackend):
    """
    Embedding backend powered by the OpenAI embeddings API.
    """

    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self.client = OpenAI(api_key=open_ai_key)

    def embed(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        response = self.client.embeddings.create(model=self.model, input=texts)
        vectors = [item.embedding for item in response.data]
        return np.array(vectors, dtype=np.float32)


class OpenAILLMBackend(LLMBackend):
    """
    LLM classifier that asks an OpenAI chat model to label questions.
    """

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0):
        self.model = model
        self.temperature = temperature
        self.client = OpenAI(api_key=open_ai_key)

    def _build_prompt(
        self,
        question: QuestionPart,
        syllabus_chunks: List[SyllabusChunk],
    ) -> List[Dict[str, str]]:
        context_lines = []
        for idx, chunk in enumerate(syllabus_chunks, start=1):
            context_lines.append(
                f"[{idx}] Cluster {chunk.cluster} | Topic {chunk.topic_id} - {chunk.topic_name}\n"
                f"AOs: {', '.join(chunk.aos)}\n"
                f"Text: {chunk.text}"
            )

        context_text = "\n\n".join(context_lines) if context_lines else "No syllabus context provided."

        system_prompt = (
            "You are a senior geography examiner. "
            "Classify each exam question into syllabus cluster/topic and AOs. "
            "Use the provided syllabus chunks and only return JSON."
        )
        user_prompt = (
            f"Question ID: {question.id}\n"
            f"Paper: {question.paper}, Question: {question.question_no}, Part: {question.part_label}\n"
            f"Marks: {question.marks}\n"
            f"Question text: {question.text}\n"
            f"Figure caption (optional): {question.figure_caption}\n\n"
            f"Syllabus context:\n{context_text}\n\n"
            "Return a JSON object with keys:\n"
            "- primary_cluster: cluster code (e.g. C1..C5)\n"
            "- primary_topic_id: topic id (use one from the context if possible)\n"
            "- secondary_topic_ids: array of up to 3 additional topic ids\n"
            "- aos: list of AOs such as AO1, AO2, AO3\n"
            "- skills: optional list of skills (e.g. data_interpretation, fieldwork_design, evaluation)\n"
            "- confidence: number between 0 and 1 reflecting your certainty"
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def classify_question(
        self,
        question: QuestionPart,
        syllabus_chunks: List[SyllabusChunk],
    ) -> LLMClassificationResult:
        messages = self._build_prompt(question, syllabus_chunks)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content or "{}"

        try:
            parsed: Dict[str, Any] = json.loads(content)
        except json.JSONDecodeError:
            parsed = {}

        fallback_topic = syllabus_chunks[0].topic_id if syllabus_chunks else "UNK"
        fallback_cluster = syllabus_chunks[0].cluster if syllabus_chunks else "UNK"

        primary_cluster = parsed.get("primary_cluster") or fallback_cluster
        primary_topic_id = parsed.get("primary_topic_id") or fallback_topic

        secondary_topic_ids = parsed.get("secondary_topic_ids") or [c.topic_id for c in syllabus_chunks[1:3]]
        secondary_topic_ids = [str(t) for t in secondary_topic_ids if t]

        aos = parsed.get("aos") or (syllabus_chunks[0].aos if syllabus_chunks else [])
        aos = [str(a).upper() for a in aos if a]

        skills = parsed.get("skills") or []
        skills = [str(s) for s in skills if s]

        confidence_raw = parsed.get("confidence", 0.5)
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        raw_response = {
            "content": content,
            "model": response.model,
            "finish_reason": response.choices[0].finish_reason,
        }

        return LLMClassificationResult(
            question_id=question.id,
            primary_cluster=primary_cluster,
            primary_topic_id=primary_topic_id,
            secondary_topic_ids=secondary_topic_ids,
            aos=sorted(set(aos)),
            skills=sorted(set(skills)),
            confidence=confidence,
            raw_response=raw_response,
        )


# =========================
# 4. DUMMY BACKENDS (for local testing)
# =========================

class DummyEmbeddingBackend(EmbeddingBackend):
    """
    Deterministic but meaningless embeddings, for wiring tests.
    Replace with sentence-transformers / HF model etc. in production.
    """

    def embed(self, texts: List[str]) -> np.ndarray:
        dim = 64
        embeddings = []
        for t in texts:
            # simple hash-based pseudo-embedding
            rng = np.random.default_rng(abs(hash(t)) % 2**32)
            embeddings.append(rng.normal(size=dim))
        return np.vstack(embeddings)


class DummyLLMBackend(LLMBackend):
    """
    Very naive rule-based classifier, for demonstration only.
    Replace classify_question() with calls to your self-hosted LLM.
    """

    def classify_question(
        self,
        question: QuestionPart,
        syllabus_chunks: List[SyllabusChunk],
    ) -> LLMClassificationResult:
        text = question.text.lower()
        # crude cluster inference
        if "tourism" in text or "tourist" in text:
            cluster = "C2"
        elif "climate" in text or "rainfall" in text or "temperature" in text:
            cluster = "C3"
        elif "fieldwork" in text or "questionnaire" in text or "sampling" in text:
            cluster = "C1"
        elif "earthquake" in text or "volcano" in text or "tectonic" in text:
            cluster = "C4"
        elif "singapore" in text:
            cluster = "C5"
        else:
            cluster = syllabus_chunks[0].cluster if syllabus_chunks else "UNK"

        # AO: extremely crude based on command words
        aos = []
        if any(w in text for w in ["state", "define", "name", "identify", "describe"]):
            aos.append("AO1")
        if any(w in text for w in ["explain", "interpret", "compare", "analyse", "analyze", "plot"]):
            aos.append("AO2")
        if any(w in text for w in ["evaluate", "justify", "to what extent", "suggest"]):
            aos.append("AO3")
        if not aos:
            aos = ["AO1"]

        # choose most similar topic from retrieved syllabus chunks
        primary_topic_id = syllabus_chunks[0].topic_id if syllabus_chunks else "UNK"
        secondary_topic_ids = [c.topic_id for c in syllabus_chunks[1:3]]

        skills = []
        if "graph" in text or "figure" in text or "table" in text:
            skills.append("data_interpretation")
        if "questionnaire" in text or "sampling" in text:
            skills.append("fieldwork_design")
        if "evaluate" in text or "to what extent" in text:
            skills.append("evaluation")

        return LLMClassificationResult(
            question_id=question.id,
            primary_cluster=cluster,
            primary_topic_id=primary_topic_id,
            secondary_topic_ids=secondary_topic_ids,
            aos=sorted(set(aos)),
            skills=sorted(set(skills)),
            confidence=0.5,  # dummy
            raw_response={"backend": "DummyLLMBackend"},
        )
