import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from .prompts import (
    CLAIM_IDENTIFICATION_QUESTION_GENERATION_PROMPT,
    CLUSTER_CLAIM_IDENTIFICATION_QUESTION_GENERATION_PROMPT,
)
from pipeline.utils.vllm_client import VLLMClient


FORBIDDEN_QUESTION_BRACKET_RE = re.compile(r"\[[^\]]+\]")
FORBIDDEN_QUESTION_SURFACE_REF_RE = re.compile(
    r"\b(?:resumo|abstract|conclus[aã]o|conclusao|sec[cç][aã]o|seccao|texto)\b",
    flags=re.IGNORECASE,
)


def _is_valid_question_surface(question_text: str) -> bool:
    """Reject questions that expose evidence labels or source-section names."""
    if FORBIDDEN_QUESTION_BRACKET_RE.search(question_text):
        return False
    if FORBIDDEN_QUESTION_SURFACE_REF_RE.search(question_text):
        return False
    return True


def build_prompt(
    abstract: str,
    conclusion: str,
    n_min_claim: int,
    n_max_claim: int,
    n_questions: int,
) -> str:
    """Fill the prompt template with document sections and generation targets."""
    return CLAIM_IDENTIFICATION_QUESTION_GENERATION_PROMPT.format(
        abstract=abstract,
        conclusion=conclusion,
        n_min_claim=n_min_claim,
        n_max_claim=n_max_claim,
        n_questions=n_questions,
    )


def build_cluster_prompt(
    cluster_id: str,
    cluster_documents: str,
    n_min_claim: int,
    n_max_claim: int,
    n_questions: int,
) -> str:
    """Fill the prompt template for cross-document cluster generation."""
    return CLUSTER_CLAIM_IDENTIFICATION_QUESTION_GENERATION_PROMPT.format(
        cluster_id=cluster_id,
        cluster_documents=cluster_documents,
        n_min_claim=n_min_claim,
        n_max_claim=n_max_claim,
        n_questions=n_questions,
    )


def _strip_code_fences(text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "",
                     text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_json_block(text: str) -> str:
    """Pull the first balanced JSON object/array from the model output."""
    stripped = _strip_code_fences(text)
    start = None
    stack: list[str] = []
    in_string: str | None = None
    escape = False

    for idx, ch in enumerate(stripped):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_string:
                in_string = None
            continue

        if ch in ('"', "'"):
            in_string = ch
            continue

        if ch in "[{":
            if start is None:
                start = idx
            stack.append("]" if ch == "[" else "}")
            continue

        if ch in "]}" and stack:
            expected = stack.pop()
            if ch != expected:
                continue
            if not stack and start is not None:
                return stripped[start: idx + 1]

    return ""


def _normalize_claims_questions(parsed: Any) -> List[Dict[str, Any]]:
    """Ensure parsed output is a list of {claim, questions} objects."""
    if not isinstance(parsed, list):
        return []

    cleaned: List[Dict[str, Any]] = []
    for item in parsed:
        if isinstance(item, dict) and "claim" in item:
            claim = str(item.get("claim", "")).strip()
            questions_raw = item.get("questions", [])
            if isinstance(questions_raw, str):
                questions_iter = [questions_raw]
            elif isinstance(questions_raw, list):
                questions_iter = questions_raw
            else:
                questions_iter = []
            questions: List[Any] = []
            for q in questions_iter:
                if isinstance(q, dict):
                    question_text = str(q.get("question", "")).strip()
                    if not question_text:
                        continue
                    if not _is_valid_question_surface(question_text):
                        logging.debug("Dropping question with forbidden surface reference: %s", question_text)
                        continue
                    cleaned_question: Dict[str, Any] = {"question": question_text}
                    question_family = str(
                        q.get("question_family")
                        or q.get("reasoning_task_type")
                        or ""
                    ).strip()
                    if question_family:
                        cleaned_question["question_family"] = question_family
                        cleaned_question["reasoning_task_type"] = question_family
                    requirements = q.get("reasoning_requirements")
                    if isinstance(requirements, list):
                        cleaned_question["reasoning_requirements"] = [
                            str(item).strip()
                            for item in requirements
                            if str(item).strip()
                        ]
                    expected_evidence_ids = q.get("expected_evidence_ids")
                    if isinstance(expected_evidence_ids, list):
                        cleaned_question["expected_evidence_ids"] = [
                            str(item).strip()
                            for item in expected_evidence_ids
                            if str(item).strip()
                        ]
                    answer_contract = str(q.get("answer_contract") or "").strip()
                    if answer_contract:
                        cleaned_question["answer_contract"] = answer_contract
                    questions.append(cleaned_question)
                    continue

                question_text = str(q).strip()
                if question_text and _is_valid_question_surface(question_text):
                    questions.append(question_text)
            if claim:
                cleaned.append({"claim": claim, "questions": questions})
        elif isinstance(item, str):
            claim = item.strip()
            if claim:
                cleaned.append({"claim": claim, "questions": []})
    return cleaned


def parse_model_response(raw_text: str) -> List[Dict[str, Any]]:
    # If the model returns chain-of-thought wrapped in <think>...</think>, parse only after the closing tag.
    lower_text = raw_text.lower()
    marker = "</think>"
    if marker in lower_text:
        cut = lower_text.rfind(marker)
        raw_text = raw_text[cut + len(marker):]

    candidate = _extract_json_block(raw_text)
    if candidate:
        try:
            return _normalize_claims_questions(json.loads(candidate))
        except json.JSONDecodeError:
            logging.debug("JSON decode failed for candidate block")

    logging.warning("Failed to parse model output; returning empty list")
    return []


def _save_raw_output(debug_raw_dir: Path, debug_tag: Optional[str], content: str) -> None:
    debug_raw_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-{debug_tag}" if debug_tag else ""
    filename = f"raw_output{suffix}-{uuid4().hex}.txt"
    (debug_raw_dir / filename).write_text(content, encoding="utf-8")


def generate_claims_and_questions(
    client: VLLMClient,
    model: str,
    abstract: str,
    conclusion: str,
    *,
    n_min_claim: int = 3,
    n_max_claim: int = 3,
    n_questions: int = 3,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    presence_penalty: float = 1.5,
    repetition_penalty: float = 1.0,
    max_tokens: int = 2048,
    reasoning_effort: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    system_prompt: Optional[str] = None,
    debug_raw_dir: Optional[Path] = None,
    debug_tag: Optional[str] = None,
) -> List[Dict[str, Any]]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    prompt = build_prompt(
        abstract,
        conclusion,
        n_min_claim,
        n_max_claim,
        n_questions,
    )
    messages.append({"role": "user", "content": prompt})

    content = client.generate_text(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        presence_penalty=presence_penalty,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        extra_body=extra_body,
    )
    parsed = parse_model_response(content)
    if not parsed and debug_raw_dir is not None:
        _save_raw_output(debug_raw_dir, debug_tag, content)
    return parsed


def generate_cluster_claims_and_questions(
    client: VLLMClient,
    model: str,
    cluster_id: str,
    cluster_documents: str,
    *,
    n_min_claim: int = 3,
    n_max_claim: int = 3,
    n_questions: int = 3,
    temperature: float = 1.0,
    top_p: float = 0.95,
    top_k: int = 20,
    min_p: float = 0.0,
    presence_penalty: float = 1.5,
    repetition_penalty: float = 1.0,
    max_tokens: int = 2048,
    reasoning_effort: Optional[str] = None,
    extra_body: Optional[Dict[str, Any]] = None,
    system_prompt: Optional[str] = None,
    debug_raw_dir: Optional[Path] = None,
    debug_tag: Optional[str] = None,
) -> List[Dict[str, Any]]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    prompt = build_cluster_prompt(
        cluster_id,
        cluster_documents,
        n_min_claim,
        n_max_claim,
        n_questions,
    )
    messages.append({"role": "user", "content": prompt})

    content = client.generate_text(
        model=model,
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        presence_penalty=presence_penalty,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        extra_body=extra_body,
    )
    parsed = parse_model_response(content)
    if not parsed and debug_raw_dir is not None:
        _save_raw_output(debug_raw_dir, debug_tag, content)
    return parsed
