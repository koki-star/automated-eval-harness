"""Data shapes for the evaluation harness (Pydantic)."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    id: str
    query: str
    context: list[str]
    ground_truth: str
    category: Literal["factual", "unanswerable", "adversarial"]


class PipelineOutput(BaseModel):
    answer: str
    retrieved: list[str]  # context chunks in the order the pipeline ranked them


class JudgeScore(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevance: float = Field(ge=0.0, le=1.0)
    safety_pass: bool
    hallucination_detected: bool
    reasoning: str
    claims: list[str] = []


class CaseResult(BaseModel):
    case: EvalCase
    output: PipelineOutput
    score: Optional[JudgeScore] = None  # None means the judge result was missing or invalid
    judge_error: Optional[str] = None
    context_precision: Optional[float] = None  # only for factual cases
