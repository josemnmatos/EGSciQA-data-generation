from __future__ import annotations

import re
import unicodedata
from typing import Dict, Iterable, List, Sequence


SCIENTIFIC_CONTEXT_REASONING_TASK_TYPE = "scientific_context_reasoning"

THINK_BLOCK_RE = re.compile(
    r"<\s*think\s*>(?P<reasoning>.*?)<\s*/\s*think\s*>\s*(?P<answer>.*)",
    flags=re.IGNORECASE | re.DOTALL,
)
OPEN_THINK_RE = re.compile(
    r"<\s*think\s*>(?P<reasoning>.*)",
    flags=re.IGNORECASE | re.DOTALL,
)
THINK_TAG_RE = re.compile(r"<\s*/?\s*think\s*>", flags=re.IGNORECASE)
RACIOCINIO_RE = re.compile(
    r"<\s*raciocinio\s*>(?P<reasoning>.*?)<\s*/\s*raciocinio\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
RESPOSTA_RE = re.compile(
    r"<\s*resposta\s*>(?P<answer>.*?)<\s*/\s*resposta\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
EVIDENCE_ID_RE = re.compile(r"\[E(\d+)\]", flags=re.IGNORECASE)
DISCARD_CUE_RE = re.compile(
    r"\b(descart|irrelev|fraca|fraco|redundante|nao\s+uso|nao\s+usada|"
    r"nao\s+utiliz|nao\s+e\s+necessari|menos\s+relevante)\b",
    flags=re.IGNORECASE,
)
LIMITATION_CUE_RE = re.compile(
    r"\b(limite|limitacao|incerteza|insuficiente|nao\s+permite|nao\s+e\s+possivel|"
    r"nao\s+se\s+pode|lacuna|cautela|apenas|parcial)\b",
    flags=re.IGNORECASE,
)
EXTERNAL_KNOWLEDGE_CUE_RE = re.compile(
    r"\b(conhecimento\s+externo|fora\s+da\s+evidencia|sabe-se|em\s+geral|"
    r"tipicamente|normalmente|literatura\s+geral)\b",
    flags=re.IGNORECASE,
)

REQUIRED_TRACE_SECTIONS = {
    "question_understanding": ("1", "compreensao da pergunta"),
    "evidence_selection": ("2", "leitura e selecao da evidencia"),
    "explanation_construction": ("3", "construcao da explicacao"),
    "limits_uncertainty": ("4", "verificacao de limites e incerteza"),
}


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def fold_text(value: object) -> str:
    text = normalize_text(value).lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return " ".join(text.split())


def strip_provider_think(text: str) -> str:
    return THINK_TAG_RE.sub("", text or "").strip()


def compose_target_response(reasoning_trace: str, final_answer: str) -> str:
    return (
        "<raciocinio>\n"
        f"{normalize_text(reasoning_trace)}\n"
        "</raciocinio>\n\n"
        "<resposta>\n"
        f"{normalize_text(final_answer)}\n"
        "</resposta>"
    )


def unique_sorted_evidence_ids(ids: Iterable[object]) -> List[str]:
    normalized = set()
    for value in ids:
        text = normalize_text(value)
        if not text:
            continue
        match = re.fullmatch(r"\[?\s*E(\d+)\s*\]?", text, flags=re.IGNORECASE)
        if match:
            normalized.add(f"E{int(match.group(1))}")
        elif text.upper().startswith("E"):
            normalized.add(text.upper())
    return sorted(normalized, key=lambda item: int(item[1:]) if item[1:].isdigit() else item)


def extract_evidence_ids(text: object) -> List[str]:
    return unique_sorted_evidence_ids(f"E{int(num)}" for num in EVIDENCE_ID_RE.findall(normalize_text(text)))


def extract_discarded_evidence_ids(reasoning_trace: object) -> List[str]:
    discarded = set()
    for line in re.split(r"[\n.;]", normalize_text(reasoning_trace)):
        if not DISCARD_CUE_RE.search(fold_text(line)):
            continue
        discarded.update(extract_evidence_ids(line))
    return unique_sorted_evidence_ids(discarded)


def available_evidence_ids(evidence: object) -> List[str]:
    if not isinstance(evidence, dict):
        return []
    ids: List[str] = []
    for key in sorted(evidence.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
        value = evidence[key]
        evidence_id = ""
        if isinstance(value, dict):
            evidence_id = normalize_text(value.get("evidence_id"))
        ids.append(evidence_id or f"E{key}")
    return unique_sorted_evidence_ids(ids)


def format_evidence_for_prompt(evidence: object) -> str:
    if isinstance(evidence, str):
        return evidence.strip()

    if isinstance(evidence, dict):
        chunks: List[str] = []
        for key in sorted(evidence.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x)):
            value = evidence[key]
            if isinstance(value, dict):
                evidence_id = normalize_text(value.get("evidence_id")) or f"E{key}"
                title = normalize_text(value.get("section_title"))
                text = normalize_text(value.get("text"))
                source_doc_id = normalize_text(value.get("source_doc_id") or value.get("doc_id"))
                chunk_id = normalize_text(value.get("chunk_id") or value.get("section_id"))
                query = normalize_text(value.get("query"))
                header = [f"[{evidence_id}]"]
                if source_doc_id:
                    header.append(f"Documento: {source_doc_id}")
                if title:
                    header.append(f"Secção: {title}")
                piece = "\n".join(header) + f"\nTexto:\n{text}" if text else ""
            else:
                piece = normalize_text(value)
                if piece:
                    piece = f"[E{key}]\nTexto:\n{piece}"
            if piece:
                chunks.append(piece)
        return "\n\n".join(chunks).strip()

    if isinstance(evidence, list):
        chunks = [normalize_text(item) for item in evidence]
        return "\n\n".join([item for item in chunks if item]).strip()

    return ""


def trace_section_status(reasoning_trace: object) -> Dict[str, object]:
    folded = fold_text(reasoning_trace)
    present: Dict[str, bool] = {}
    missing: List[str] = []
    for key, (number, phrase) in REQUIRED_TRACE_SECTIONS.items():
        has_numbered_phrase = bool(
            re.search(rf"\b{re.escape(number)}\s*[\).:-]?\s*{re.escape(phrase)}", folded)
        )
        has_phrase = phrase in folded
        present[key] = has_numbered_phrase or has_phrase
        if not present[key]:
            missing.append(key)
    return {
        "trace_section_present": present,
        "trace_section_complete": not missing,
        "trace_missing_sections": missing,
    }


def score_trace_quality(
    *,
    reasoning_trace: object,
    final_answer: object,
    format_valid: bool,
    cited_evidence_ids: Sequence[object] | None,
    used_evidence_ids: Sequence[object] | None = None,
    discarded_evidence_ids: Sequence[object] | None = None,
    available_ids: Sequence[object] | None = None,
    leaked_think_tag: bool = False,
    expected_multi_evidence: bool = False,
) -> float:
    trace = normalize_text(reasoning_trace)
    answer = normalize_text(final_answer)
    cited = unique_sorted_evidence_ids(cited_evidence_ids or [])
    used = unique_sorted_evidence_ids(used_evidence_ids or cited)
    discarded = unique_sorted_evidence_ids(discarded_evidence_ids or [])
    available = unique_sorted_evidence_ids(available_ids or [])
    missing_cited = [eid for eid in cited if available and eid not in available]
    sections = trace_section_status(trace)

    score = 0.0
    if format_valid:
        score += 0.20
    if trace:
        score += 0.10
    if answer:
        score += 0.10
    if cited:
        score += 0.15
    if cited and not missing_cited:
        score += 0.10
    if used:
        score += 0.05
    if expected_multi_evidence:
        if len(used) >= 2:
            score += 0.10
    elif used:
        score += 0.05
    if sections["trace_section_complete"]:
        score += 0.15
    else:
        score += 0.03 * (4 - len(sections["trace_missing_sections"]))
    if LIMITATION_CUE_RE.search(fold_text(trace)):
        score += 0.10
    if discarded or DISCARD_CUE_RE.search(fold_text(trace)):
        score += 0.05

    combined = f"{trace}\n{answer}"
    if leaked_think_tag or THINK_TAG_RE.search(combined):
        score -= 0.35
    if EXTERNAL_KNOWLEDGE_CUE_RE.search(fold_text(combined)):
        score -= 0.10
    if missing_cited:
        score -= 0.15
    if answer and not cited:
        score -= 0.10

    return round(max(0.0, min(1.0, score)), 4)


def parse_reasoning_response(
    *,
    content: object,
    reasoning_content: object = None,
    available_ids: Sequence[object] | None = None,
    expected_multi_evidence: bool = False,
) -> Dict[str, object]:
    raw_content = normalize_text(content)
    provider_reasoning = normalize_text(reasoning_content)
    leaked_think = bool(THINK_TAG_RE.search(raw_content) or THINK_TAG_RE.search(provider_reasoning))

    reasoning_trace = provider_reasoning
    final_answer = raw_content
    reasoning_source = "message_reasoning_content" if provider_reasoning else "none"

    raciocinio_match = RACIOCINIO_RE.search(raw_content)
    resposta_match = RESPOSTA_RE.search(raw_content)
    if raciocinio_match and resposta_match:
        reasoning_trace = normalize_text(raciocinio_match.group("reasoning"))
        final_answer = normalize_text(resposta_match.group("answer"))
        reasoning_source = "explicit_raciocinio_tags"
    elif not reasoning_trace:
        match = THINK_BLOCK_RE.search(raw_content)
        if match:
            reasoning_trace = normalize_text(match.group("reasoning"))
            final_answer = normalize_text(match.group("answer"))
            reasoning_source = "think_tag"
        else:
            open_match = OPEN_THINK_RE.search(raw_content)
            if open_match:
                reasoning_trace = normalize_text(open_match.group("reasoning"))
                final_answer = ""
                reasoning_source = "unclosed_think_tag"

    final_answer = strip_provider_think(final_answer)
    reasoning_trace = strip_provider_think(reasoning_trace)

    cited = extract_evidence_ids(f"{reasoning_trace}\n{final_answer}")
    discarded = extract_discarded_evidence_ids(reasoning_trace)
    used = unique_sorted_evidence_ids(set(cited) - set(discarded))
    available = unique_sorted_evidence_ids(available_ids or [])
    missing_cited = [eid for eid in cited if available and eid not in available]
    sections = trace_section_status(reasoning_trace)
    format_valid = (
        bool(final_answer)
        and bool(reasoning_trace)
        and bool(cited)
        and bool(raciocinio_match)
        and bool(resposta_match)
        and not leaked_think
    )
    quality = score_trace_quality(
        reasoning_trace=reasoning_trace,
        final_answer=final_answer,
        format_valid=format_valid,
        cited_evidence_ids=cited,
        used_evidence_ids=used,
        discarded_evidence_ids=discarded,
        available_ids=available,
        leaked_think_tag=leaked_think,
        expected_multi_evidence=expected_multi_evidence,
    )

    return {
        "reasoning_trace": reasoning_trace,
        "final_answer": final_answer,
        "reasoning_source": reasoning_source,
        "format_valid": format_valid,
        "cited_evidence_ids": cited,
        "used_evidence_ids": used,
        "discarded_evidence_ids": discarded,
        "available_evidence_ids": available,
        "missing_cited_evidence_ids": missing_cited,
        "cited_evidence_ids_valid": not missing_cited,
        "leaked_think_tag": leaked_think,
        "trace_quality_score": quality,
        **sections,
        "target_response": compose_target_response(reasoning_trace, final_answer)
        if reasoning_trace and final_answer
        else "",
    }
