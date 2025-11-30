"""
LLM Pipeline for Exam Audit:
- Syllabus ontology + embeddings
- Exam question parsing
- Retrieval-augmented LLM classification
- Aggregation & evaluation

Designed for self-hosted models (GovCloud etc.).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Optional, Tuple, Any
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
# Optional: only if you want to parse PDFs directly
# import pdfplumber


# =========================
# 1. CONFIG
# =========================

@dataclass
class PipelineConfig:
    syllabus_pdf: Path = Path("geography_syllabus_2025.pdf")
    exam_pdf: Path = Path("geography_exam_2025_paper1.pdf")
    output_dir: Path = Path("outputs")

    # retrieval / LLM parameters
    top_k_syllabus_chunks: int = 5
    max_question_tokens: int = 512

    # evaluation
    gold_labels_csv: Optional[Path] = None  # e.g. Path("gold_labels_geography.csv")

    # blueprint (illustrative)
    blueprint_cluster_marks: Dict[str, int] = field(default_factory=lambda: {
        "C1": 35,  # Geography in Everyday Life
        "C2": 15,  # Tourism
        "C3": 15,  # Climate
        "C4": 15,  # Tectonics
        "C5": 20,  # Singapore
    })
    blueprint_ao_marks: Dict[str, int] = field(default_factory=lambda: {
        "AO1": 30,
        "AO2": 40,
        "AO3": 30,
    })


# =========================
# 2. DATA MODELS
# =========================

@dataclass
class SyllabusChunk:
    id: str
    cluster: str        # e.g. "C2"
    topic_id: str       # e.g. "2.1"
    topic_name: str     # e.g. "Tourism Activity"
    text: str
    aos: List[str]      # e.g. ["AO1", "AO2"]
    keywords: List[str] = field(default_factory=list)
    embedding: Optional[np.ndarray] = None


@dataclass
class QuestionPart:
    id: str             # e.g. "P1_Q2_a_ii"
    paper: str          # e.g. "P1"
    question_no: str    # e.g. "2"
    part_label: str     # e.g. "a(ii)"
    text: str
    marks: int
    figure_caption: Optional[str] = None
    embedding: Optional[np.ndarray] = None


@dataclass
class LLMClassificationResult:
    question_id: str
    primary_cluster: str
    primary_topic_id: str
    secondary_topic_ids: List[str]
    aos: List[str]
    skills: List[str]
    confidence: float
    raw_response: Dict[str, Any] = field(default_factory=dict)


# =========================
# 3. EMBEDDING & LLM BACKENDS (ABSTRACT)
# =========================

class EmbeddingBackend(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Return an array of shape (len(texts), dim).
        """
        ...


class LLMBackend(ABC):
    @abstractmethod
    def classify_question(
        self,
        question: QuestionPart,
        syllabus_chunks: List[SyllabusChunk],
    ) -> LLMClassificationResult:
        """
        Given a question + retrieved syllabus context, return a structured classification.
        """
        ...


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
            raw_response={"backend": "DummyLLMBackend"}
        )


# =========================
# 5. SYLLABUS ONTOLOGY + RETRIEVAL
# =========================

class SyllabusOntology:
    def __init__(self, chunks: List[SyllabusChunk]):
        self.chunks = chunks
        self.embeddings: Optional[np.ndarray] = None  # shape (N, dim)

    def build_index(self, embedder: EmbeddingBackend):
        texts = [c.text for c in self.chunks]
        self.embeddings = embedder.embed(texts)

    def retrieve(self, query_text: str, embedder: EmbeddingBackend, top_k: int = 5) -> List[SyllabusChunk]:
        if self.embeddings is None:
            raise RuntimeError("Call build_index() first.")
        query_emb = embedder.embed([query_text])[0]  # shape (dim,)
        # cosine similarity
        sims = self.embeddings @ query_emb / (
            np.linalg.norm(self.embeddings, axis=1) * (np.linalg.norm(query_emb) + 1e-8)
        )
        idx = np.argsort(-sims)[:top_k]
        return [self.chunks[i] for i in idx]


def build_syllabus_ontology_from_json(json_path: Path) -> SyllabusOntology:
    """
    Preferred: manually curate a JSON syllabus file instead of scraping PDF.
    JSON schema:
    [
      {
        "id": "C2_T2.1_1",
        "cluster": "C2",
        "topic_id": "2.1",
        "topic_name": "Tourism Activity",
        "text": "... full paragraph ...",
        "aos": ["AO1","AO2"],
        "keywords": ["tourist arrivals", "destination life cycle"]
      },
      ...
    ]
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    chunks = []
    for row in data:
        chunks.append(SyllabusChunk(
            id=row["id"],
            cluster=row["cluster"],
            topic_id=row["topic_id"],
            topic_name=row["topic_name"],
            text=row["text"],
            aos=row.get("aos", []),
            keywords=row.get("keywords", []),
        ))
    return SyllabusOntology(chunks)


# OPTIONAL: example of rough PDF -> JSON syllabus extraction stub
def parse_syllabus_pdf_to_json_stub(pdf_path: Path, out_json: Path):
    """
    Stub: you should replace this with real pdfplumber parsing + manual cleaning.

    This just creates an empty JSON skeleton for you to fill.
    """
    print(f"[WARN] parse_syllabus_pdf_to_json_stub() called for {pdf_path}. "
          f"Please replace with real parsing or manual JSON creation.")
    if out_json.exists():
        print("JSON already exists, not overwriting.")
        return
    # Example skeleton with a couple of chunks
    skeleton = [
        {
            "id": "C1_T1.3_1",
            "cluster": "C1",
            "topic_id": "1.3",
            "topic_name": "Geographical Methods",
            "text": "Fieldwork methods including sampling, questionnaire design, and data interpretation.",
            "aos": ["AO1", "AO2"],
            "keywords": ["fieldwork", "sampling", "questionnaire", "Gallop Extension"]
        },
        {
            "id": "C2_T2.1_1",
            "cluster": "C2",
            "topic_id": "2.1",
            "topic_name": "Tourism Activity",
            "text": "Tourist arrivals, factors influencing growth in tourism, destination life cycle.",
            "aos": ["AO1", "AO2"],
            "keywords": ["tourism", "tourist", "destination"]
        },
    ]
    out_json.write_text(json.dumps(skeleton, indent=2), encoding="utf-8")
    print(f"Skeleton syllabus JSON written to {out_json}")


# =========================
# 6. EXAM QUESTION PARSING
# =========================

def parse_exam_from_json(json_path: Path) -> List[QuestionPart]:
    """
    Preferred: manually annotate exam questions into JSON.
    Schema:
    [
      {
        "id": "P1_Q1_a_i",
        "paper": "P1",
        "question_no": "1",
        "part_label": "a(i)",
        "text": "Describe one advantage of stratified sampling...",
        "marks": 2,
        "figure_caption": "Figure 1: Map of Gallop Extension"
      },
      ...
    ]
    """
    data = json.loads(json_path.read_text(encoding="utf-8"))
    parts = []
    for row in data:
        parts.append(QuestionPart(
            id=row["id"],
            paper=row["paper"],
            question_no=row["question_no"],
            part_label=row["part_label"],
            text=row["text"],
            marks=int(row["marks"]),
            figure_caption=row.get("figure_caption"),
        ))
    return parts


def parse_exam_pdf_to_json_stub(pdf_path: Path, out_json: Path):
    """
    Stub: same idea as syllabus – realistically you’d manually curate or use a friendly UI.
    """
    print(f"[WARN] parse_exam_pdf_to_json_stub() called for {pdf_path}. "
          f"Please replace with real parsing or manual JSON creation.")
    if out_json.exists():
        print("JSON already exists, not overwriting.")
        return
    skeleton = [
        {
            "id": "P1_Q1_a_i",
            "paper": "P1",
            "question_no": "1",
            "part_label": "a(i)",
            "text": "Describe one advantage of stratified sampling for this fieldwork investigation.",
            "marks": 2,
            "figure_caption": "Figure 1: Map of Gallop Extension"
        },
        {
            "id": "P1_Q2_b_i",
            "paper": "P1",
            "question_no": "2",
            "part_label": "b(i)",
            "text": "Explain two environmental impacts of tourism at the Painted Rocks.",
            "marks": 4,
            "figure_caption": "Figure 3: Photos of Painted Rocks"
        },
        {
            "id": "P1_Q3_b",
            "paper": "P1",
            "question_no": "3",
            "part_label": "b",
            "text": "To what extent do you consider international agreements effective in reducing climate change?",
            "marks": 9,
            "figure_caption": "Figure 5: Climate risk map"
        },
    ]
    out_json.write_text(json.dumps(skeleton, indent=2), encoding="utf-8")
    print(f"Skeleton exam JSON written to {out_json}")


# =========================
# 7. PIPELINE ORCHESTRATOR
# =========================

class ExamAuditPipeline:
    def __init__(
        self,
        config: PipelineConfig,
        embedder: EmbeddingBackend,
        llm: LLMBackend,
        syllabus_ontology: SyllabusOntology,
    ):
        self.config = config
        self.embedder = embedder
        self.llm = llm
        self.syllabus = syllabus_ontology

    def analyze_exam(self, questions: List[QuestionPart]) -> List[LLMClassificationResult]:
        results: List[LLMClassificationResult] = []
        for q in questions:
            retrieved = self.syllabus.retrieve(
                query_text=q.text,
                embedder=self.embedder,
                top_k=self.config.top_k_syllabus_chunks,
            )
            res = self.llm.classify_question(q, retrieved)
            results.append(res)
        return results

    def aggregate_results(
        self,
        questions: List[QuestionPart],
        results: List[LLMClassificationResult],
    ) -> Dict[str, pd.DataFrame]:
        df_q = pd.DataFrame([asdict(q) for q in questions])
        df_r = pd.DataFrame([asdict(r) for r in results])
        df = df_q.merge(df_r, left_on="id", right_on="question_id", how="left")

        # Expand AO list
        df_exploded_ao = df.explode("aos").rename(columns={"aos": "ao"})
        # marks by cluster
        cluster_summary = (
            df.groupby("primary_cluster")["marks"]
            .sum()
            .reset_index()
            .rename(columns={"marks": "marks_total"})
        )
        # marks by AO
        ao_summary = (
            df_exploded_ao.groupby("ao")["marks"]
            .sum()
            .reset_index()
            .rename(columns={"marks": "marks_total"})
        )
        # marks by topic
        topic_summary = (
            df.groupby(["primary_cluster", "primary_topic_id"])["marks"]
            .sum()
            .reset_index()
            .rename(columns={"marks": "marks_total"})
        )

        return {
            "items": df,
            "cluster_summary": cluster_summary,
            "ao_summary": ao_summary,
            "topic_summary": topic_summary,
        }

    def compare_with_blueprint(
        self,
        cluster_summary: pd.DataFrame,
        ao_summary: pd.DataFrame,
    ) -> Dict[str, pd.DataFrame]:
        # cluster comparison
        df_cluster_bp = pd.DataFrame(
            [
                {"primary_cluster": k, "blueprint_marks": v}
                for k, v in self.config.blueprint_cluster_marks.items()
            ]
        )
        df_cluster = cluster_summary.merge(
            df_cluster_bp, on="primary_cluster", how="outer"
        ).fillna(0)
        df_cluster["diff"] = df_cluster["marks_total"] - df_cluster["blueprint_marks"]

        # AO comparison
        df_ao_bp = pd.DataFrame(
            [{"ao": k, "blueprint_marks": v} for k, v in self.config.blueprint_ao_marks.items()]
        )
        df_ao = ao_summary.merge(df_ao_bp, on="ao", how="outer").fillna(0)
        df_ao["diff"] = df_ao["marks_total"] - df_ao["blueprint_marks"]

        return {"cluster_vs_blueprint": df_cluster, "ao_vs_blueprint": df_ao}

    def evaluate_against_gold(
        self,
        results: List[LLMClassificationResult],
        gold_csv: Path,
    ) -> Dict[str, Any]:
        """
        Gold CSV expected columns:
        question_id,cluster,topic_id,aos (comma-separated)
        """
        df_pred = pd.DataFrame([asdict(r) for r in results])
        df_gold = pd.read_csv(gold_csv)

        # Topic/cluster accuracy
        merged = df_gold.merge(df_pred, on="question_id", suffixes=("_gold", "_pred"))
        topic_acc = (merged["topic_id"] == merged["primary_topic_id"]).mean()
        cluster_acc = (merged["cluster"] == merged["primary_cluster"]).mean()

        # AO F1 (micro) for multi-label
        def parse_ao_list(x: Any) -> List[str]:
            if isinstance(x, list):
                return x
            if isinstance(x, str):
                return [s.strip() for s in x.split(",") if s.strip()]
            return []

        gold_ao_lists = merged["aos_gold"].apply(parse_ao_list)
        pred_ao_lists = merged["aos"].apply(parse_ao_list)

        labels = sorted({ao for lst in gold_ao_lists for ao in lst}.union(
                        {ao for lst in pred_ao_lists for ao in lst}))

        tp = fp = fn = 0
        for g_list, p_list in zip(gold_ao_lists, pred_ao_lists):
            g_set = set(g_list)
            p_set = set(p_list)
            tp += len(g_set & p_set)
            fp += len(p_set - g_set)
            fn += len(g_set - p_set)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {
            "topic_accuracy": topic_acc,
            "cluster_accuracy": cluster_acc,
            "ao_micro_precision": precision,
            "ao_micro_recall": recall,
            "ao_micro_f1": f1,
            "n_items": len(merged),
            "labels": labels,
        }


# =========================
# 8. MAIN ENTRYPOINT
# =========================

def main():
    # Local import to avoid circular dependency at module load time
    from llm import OpenAIEmbeddingBackend, OpenAILLMBackend

    cfg = PipelineConfig()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: prepare syllabus JSON (once-off) ----
    syllabus_json = cfg.output_dir / "syllabus_geography_ontology.json"
    if not syllabus_json.exists():
        # TODO: replace this stub with real parsing or manual JSON creation
        parse_syllabus_pdf_to_json_stub(cfg.syllabus_pdf, syllabus_json)

    syllabus_ontology = build_syllabus_ontology_from_json(syllabus_json)

    # ---- Step 2: build syllabus embedding index ----
    embedder = OpenAIEmbeddingBackend()
    syllabus_ontology.build_index(embedder)

    # ---- Step 3: prepare exam JSON (once-off per paper) ----
    exam_json = cfg.output_dir / "geography_exam_paper1_items.json"
    if not exam_json.exists():
        # TODO: replace this stub with real parsing or manual JSON creation
        parse_exam_pdf_to_json_stub(cfg.exam_pdf, exam_json)

    questions = parse_exam_from_json(exam_json)

    # ---- Step 4: run LLM classification per question ----
    llm = OpenAILLMBackend()
    pipeline = ExamAuditPipeline(cfg, embedder, llm, syllabus_ontology)
    results = pipeline.analyze_exam(questions)

    # Save raw results
    df_results = pd.DataFrame([asdict(r) for r in results])
    df_results.to_json(cfg.output_dir / "llm_results.json", orient="records", indent=2)

    # ---- Step 5: aggregate & compare with blueprint ----
    aggs = pipeline.aggregate_results(questions, results)
    comp = pipeline.compare_with_blueprint(
        cluster_summary=aggs["cluster_summary"],
        ao_summary=aggs["ao_summary"],
    )

    # Save key tables
    aggs["cluster_summary"].to_csv(cfg.output_dir / "cluster_summary.csv", index=False)
    aggs["ao_summary"].to_csv(cfg.output_dir / "ao_summary.csv", index=False)
    aggs["topic_summary"].to_csv(cfg.output_dir / "topic_summary.csv", index=False)
    comp["cluster_vs_blueprint"].to_csv(
        cfg.output_dir / "cluster_vs_blueprint.csv", index=False
    )
    comp["ao_vs_blueprint"].to_csv(
        cfg.output_dir / "ao_vs_blueprint.csv", index=False
    )

    print("=== Aggregated cluster marks ===")
    print(aggs["cluster_summary"])
    print("\n=== Aggregated AO marks ===")
    print(aggs["ao_summary"])
    print("\n=== Cluster vs blueprint (diff) ===")
    print(comp["cluster_vs_blueprint"])
    print("\n=== AO vs blueprint (diff) ===")
    print(comp["ao_vs_blueprint"])

    # ---- Step 6: optional evaluation against gold labels ----
    if cfg.gold_labels_csv and cfg.gold_labels_csv.exists():
        eval_metrics = pipeline.evaluate_against_gold(results, cfg.gold_labels_csv)
        print("\n=== Evaluation against gold labels ===")
        for k, v in eval_metrics.items():
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
