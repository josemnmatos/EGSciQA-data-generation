
import threading
import argparse
import concurrent.futures as cf
import json
import logging
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from .prompts import SYSTEM_PROMPT_RAG, SYSTEM_PROMPT_SECTIONS
from .tools import DEFAULT_EMBED_MODEL, ArticleIndex, SectionIndex, ToolRunner
from pipeline.utils.vllm_client import VLLMClient

logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s %(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stderr,
)
log = logging.getLogger(__name__)

# Silence noisy HTTP-level logs from the OpenAI / httpx client
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)


MODEL_BASE_URL = "http://localhost:8080/v1"
MODEL_NAME = "Qwen3.5-27B"
DEFAULT_OUTPUT_PATH = Path("output/EngTec_25_02_26/final.answers.jsonl")
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_K = 5
DEFAULT_TOP_P = 0.95
DEFAULT_MIN_P = 0.0
DEFAULT_PRESENCE_PENALTY = 1.5
DEFAULT_REPETITION_PENALTY = 1.0
DEFAULT_MAX_TOKENS = 4096
DEFAULT_CLUSTER_RETRIEVAL_MODE = "synthetic"
DEFAULT_CLUSTER_TOP_K_PER_DOC = 2
DEFAULT_MAX_CLUSTER_DOCS = 6
DEFAULT_MAX_CLUSTER_EVIDENCE_ITEMS = 12
DEFAULT_MIN_CLUSTER_DISTINCT_DOCS = 2
DEFAULT_CLUSTER_HYBRID_MIN_QUERIES = 3
DEFAULT_CLUSTER_HYBRID_MAX_QUERIES = 8

# Regex to extract <tool_call>...</tool_call> blocks from model output
_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL
)

HYBRID_QUERY_SYSTEM_PROMPT = """\
És um gerador de consultas de recuperação para documentos científicos em português.
Cria consultas curtas que ajudem um motor de embeddings a encontrar evidência textual.

Regras:
- Não respondas à pergunta.
- Não inventes factos, resultados, números ou títulos.
- Usa a pergunta, a alegação, o rótulo do cluster e os títulos dos documentos como pistas.
- Prefere referir os documentos pelos títulos quando isso ajudar.
- Gera consultas variadas: métodos, resultados, conclusões, comparações e termos técnicos.
- Responde apenas com JSON válido no formato {"queries": ["...", "..."]}.
"""

FRONT_MATTER_TITLE_RE = re.compile(
    r"^\s*(?:"
    r"agradecimentos?|"
    r"dedicatoria|dedicatorias|"
    r"palavras\s*[- ]?\s*chave|"
    r"keywords?|"
    r"indice(?:\s+de\s+(?:figuras|tabelas|quadros))?|"
    r"lista\s+de\s+(?:figuras|tabelas|quadros|abreviaturas|simbolos|siglas)|"
    r"juri|composicao\s+do\s+juri|"
    r"declaracao|declaracoes"
    r")\b",
    re.IGNORECASE,
)


class AgenticRetriever:
    """Prompt-based agentic RAG loop — no server-side tool-call parser needed.

    Modes
    -----
    - ``rag``      : embedding search (procurar_no_artigo / ler_chunk)
    - ``sections`` : section browse   (listar_seccoes / ler_seccao / selecionar_seccao)
    """

    VALID_MODES = ("rag", "sections")

    def __init__(
        self,
        *,
        document_text: str | None = None,
        index: ArticleIndex | None = None,
        section_index: SectionIndex | None = None,
        mode: str = "rag",
        model_base_url: str = MODEL_BASE_URL,
        model_name: str = MODEL_NAME,
        temperature: float = DEFAULT_TEMPERATURE,
        top_k: int = DEFAULT_TOP_K,
        top_p: float = DEFAULT_TOP_P,
        min_p: float = DEFAULT_MIN_P,
        presence_penalty: float = DEFAULT_PRESENCE_PENALTY,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: Optional[str] = None,
        embedding_model: str = DEFAULT_EMBED_MODEL,
        embedding_device: str | None = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"mode deve ser um de {self.VALID_MODES}, recebido: {mode!r}"
            )
        self.mode = mode
        self.client = VLLMClient(
            base_url=model_base_url,
            api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
        )
        self.model_name = model_name
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.extra_body = extra_body

        # Build / reuse indexes depending on mode
        if mode == "rag":
            if not index and not document_text:
                raise ValueError(
                    "Modo rag: fornece document_text ou index inicializado."
                )
            self.index = index or ArticleIndex(
                document_text or "",
                embed_model_name=embedding_model,
                embed_device=embedding_device,
            )
            self.section_index = None
        else:  # sections
            if not section_index and not document_text:
                raise ValueError(
                    "Modo sections: fornece document_text ou section_index inicializado."
                )
            self.section_index = section_index or SectionIndex(
                document_text or ""
            )
            self.index = None

        self.tools = ToolRunner(
            index=self.index, section_index=self.section_index
        )

    # ---- tool dispatch -----------------------------------------------------

    def _execute_tool(self, name: str, arguments: Dict) -> str:
        # RAG mode tools
        if name == "procurar_no_artigo":
            return self.tools.procurar_no_artigo(
                texto_para_procura=arguments.get("texto_para_procura", ""),
                top_k=int(arguments.get("top_k", self.top_k)),
            )
        if name == "ler_chunk":
            return self.tools.ler_chunk(arguments.get("chunk_id", ""))
        # Section mode tools
        if name == "listar_seccoes":
            return self.tools.listar_seccoes()
        if name == "ler_seccao":
            return self.tools.ler_seccao(
                arguments.get("section_id", "")
            )
        if name == "selecionar_seccao":
            return self.tools.selecionar_seccao(
                arguments.get("section_id", ""),
                arguments.get("motivo", ""),
            )
        return "Ferramenta desconhecida."

    @staticmethod
    def _parse_tool_calls(text: str) -> List[Dict]:
        """Extract tool calls from <tool_call>JSON</tool_call> blocks."""
        calls: List[Dict] = []
        for match in _TOOL_CALL_RE.finditer(text):
            try:
                obj = json.loads(match.group(1))
                if "name" in obj:
                    calls.append(obj)
            except json.JSONDecodeError:
                continue
        return calls

    def ask(self, question: str, max_turns: int = 10) -> Dict:
        log.debug("[%s] Q: %s", self.mode, question[:120])

        # Select system prompt per mode
        system_prompt = (
            SYSTEM_PROMPT_RAG if self.mode == "rag" else SYSTEM_PROMPT_SECTIONS
        )

        messages: List[Dict] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question},
        ]

        # In sections mode, keep only explicitly selected sections (golden set).
        # In rag mode, keep retrieved chunks.
        retrieved_evidence: List[Dict] = []

        # --- Pre-retrieval injection (mode-dependent) ---
        if self.mode == "rag":
            initial_hits = self.tools.procurar_no_artigo(
                question, top_k=self.top_k
            )
            log.debug("Initial retrieval returned %d chars of evidence",
                      len(initial_hits))
            # Store the initial retrieval evidence
            try:
                parsed_hits = json.loads(initial_hits)
                if isinstance(parsed_hits, list):
                    for h in parsed_hits:
                        retrieved_evidence.append({
                            "tool": "procurar_no_artigo",
                            "turn": 0,
                            **h,
                        })
            except (json.JSONDecodeError, TypeError):
                pass
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Resultado automático da pesquisa inicial (procurar_no_artigo):\n"
                        + initial_hits
                        + "\n\nAnalisa as passagens e responde à questão. "
                        "Se precisares de mais detalhe, usa as ferramentas."
                    ),
                },
            )
        else:  # sections — inject the table of contents up front
            toc = self.tools.listar_seccoes()
            log.debug("Injected TOC with %d chars", len(toc))
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Índice do documento (listar_seccoes):\n"
                        + toc
                        + "\n\nAnalisa os títulos e lê as secções relevantes "
                        "para responder à questão."
                    ),
                },
            )

        for turn in range(max_turns):
            log.debug("Turn %d/%d — sending %d messages",
                      turn + 1, max_turns, len(messages))
            try:
                text = self.client.generate_text(
                    model=self.model_name,
                    messages=messages,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    presence_penalty=self.presence_penalty,
                    max_tokens=self.max_tokens,
                    reasoning_effort=self.reasoning_effort,
                    min_p=self.min_p,
                    repetition_penalty=self.repetition_penalty,
                    extra_body=self.extra_body,
                )
            except Exception as exc:
                log.error("LLM request failed on turn %d: %s", turn + 1, exc)
                return {
                    "answer": None,
                    "error": f"LLM error turn {turn + 1}: {exc}",
                    "messages": messages,
                    "retrieved_evidence": retrieved_evidence,
                }
            log.debug("Turn %d raw output (%d chars): %.200s…",
                      turn + 1, len(text), text)
            tool_calls = self._parse_tool_calls(text)

            if not tool_calls:
                # No tool calls → final answer
                messages.append({"role": "assistant", "content": text})
                log.debug("Final answer after %d turn(s) (%d chars)",
                          turn + 1, len(text))
                return {
                    "answer": text,
                    "messages": messages,
                    "retrieved_evidence": retrieved_evidence,
                }

            # Record assistant message, then execute each tool call
            messages.append({"role": "assistant", "content": text})

            results_parts: List[str] = []
            for call in tool_calls:
                name = call.get("name", "")
                args = call.get("arguments", {})
                log.debug("  Turn %d tool: %s(%s)", turn + 1, name,
                          json.dumps(args, ensure_ascii=False)[:120])
                result = self._execute_tool(name, args)
                results_parts.append(
                    f"Resultado de {name}:\n{result}"
                )
                # Capture evidence: explicit selections in sections mode, chunks in rag mode.
                if name in ("procurar_no_artigo", "ler_chunk", "selecionar_seccao"):
                    try:
                        parsed = json.loads(result)
                        items = parsed if isinstance(
                            parsed, list) else [parsed]
                        for item in items:
                            retrieved_evidence.append({
                                "tool": name,
                                "turn": turn + 1,
                                **item,
                            })
                    except (json.JSONDecodeError, TypeError):
                        pass

            # Feed all tool results back as a single user message
            messages.append(
                {"role": "user", "content": "\n\n".join(results_parts)}
            )

        # Max turns exhausted — return partial result instead of crashing
        log.warning("Max turns (%d) reached without final answer", max_turns)
        last_assistant = next(
            (m["content"]
             for m in reversed(messages) if m["role"] == "assistant"),
            "",
        )
        return {
            "answer": last_assistant,
            "error": f"max_turns ({max_turns}) reached",
            "messages": messages,
            "retrieved_evidence": retrieved_evidence,
        }


def _load_text(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Documento não encontrado em {path}")
    return path.read_text(encoding="utf-8")


def _load_claims_questions(jsonl_path: Path) -> List[Dict]:
    records: List[Dict] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _load_resume_question_ids(output_path: Path, *, retry_errors: bool = False) -> set[str]:
    processed: set[str] = set()
    if not output_path.exists():
        return processed

    with output_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                log.warning(
                    "Ignoring malformed resume line %s in %s: %s",
                    line_no,
                    output_path,
                    exc,
                )
                continue
            if retry_errors and record.get("error"):
                continue
            question_id = str(record.get("question_id") or "").strip()
            if question_id:
                processed.add(question_id)
    return processed


def _flatten_questions(records: Iterable[Dict]) -> List[Dict]:
    items: List[Dict] = []
    for rec in records:
        question_id = str(rec.get("question_id") or "").strip()
        doc_id = str(rec.get("doc_id") or rec.get("doc_ic") or "").strip()
        question = str(rec.get("question") or "").strip()
        claim = str(rec.get("claim") or "").strip()
        if not question_id or not doc_id or not question:
            continue
        source_doc_ids = rec.get("source_doc_ids")
        if isinstance(source_doc_ids, list):
            source_doc_ids = [str(item).strip()
                              for item in source_doc_ids if str(item).strip()]
        else:
            source_doc_ids = []
        source_doc_titles = rec.get("source_doc_titles")
        if isinstance(source_doc_titles, list):
            source_doc_titles = [
                str(item).strip()
                for item in source_doc_titles
                if str(item).strip()
            ]
        else:
            source_doc_titles = []
        metadata = rec.get("metadata") if isinstance(
            rec.get("metadata"), dict) else {}
        source_type = str(
            rec.get("source_type") or metadata.get("source_type") or ""
        ).strip()
        cluster_id = str(rec.get("cluster_id") or metadata.get("cluster_id") or "").strip()
        cluster_label = str(rec.get("cluster_label") or metadata.get("cluster_label") or "").strip()
        items.append({
            "question_id": question_id,
            "doc_id": doc_id,
            "claim": claim,
            "question": question,
            "source_type": source_type,
            "source_doc_ids": source_doc_ids,
            "source_doc_titles": source_doc_titles,
            "cluster_id": cluster_id,
            "cluster_label": cluster_label,
        })
    return items


def _load_corpus_texts(parquet_path: Path) -> Dict[str, str]:
    df = pd.read_parquet(parquet_path, columns=["doc_id", "text"])
    df["doc_id"] = df["doc_id"].astype(str)
    df["text"] = df["text"].astype(str)
    return dict(zip(df["doc_id"], df["text"]))


def _resolve_question_doc_text(q: Dict, corpus: Dict[str, str]) -> str:
    doc_text = corpus.get(q["doc_id"])
    if doc_text:
        return doc_text

    source_doc_ids = q.get("source_doc_ids") or []
    parts: List[str] = []
    for doc_id in source_doc_ids:
        text = corpus.get(str(doc_id))
        if text:
            parts.append(f"# Document {doc_id}\n\n{text}")
    return "\n\n".join(parts)


_write_lock = threading.Lock()


def _process_single_question(
    q: Dict,
    index: ArticleIndex | None,
    section_index: SectionIndex | None,
    mode: str,
    model_base_url: str,
    model_name: str,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    presence_penalty: float,
    repetition_penalty: float,
    max_tokens: int,
    reasoning_effort: Optional[str],
    extra_body: Optional[Dict[str, Any]],
    max_turns: int,
) -> Dict:
    """Run the agent for one question; always returns a result dict."""
    agent = AgenticRetriever(
        index=index,
        section_index=section_index,
        mode=mode,
        model_base_url=model_base_url,
        model_name=model_name,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        presence_penalty=presence_penalty,
        repetition_penalty=repetition_penalty,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        extra_body=extra_body,
    )
    try:
        result = agent.ask(q["question"], max_turns=max_turns)
    except Exception as exc:
        log.error("Exception for question '%s': %s", q["question"][:80], exc)
        result = {"answer": None, "error": str(
            exc), "messages": [], "retrieved_evidence": []}

    return {
        "question_id": q.get("question_id", ""),
        "doc_id": q["doc_id"],
        "mode": mode,
        "answer": result.get("answer"),
        "error": result.get("error"),
        "retrieved_evidence": result.get("retrieved_evidence", []),
    }


def _section_title_for_chunk(
    section_index: SectionIndex | None,
    start: int | None,
    end: int | None,
) -> str:
    if not section_index or start is None:
        return ""

    chunk_end = end if end is not None else start
    best_title = ""
    best_overlap = -1
    for section in section_index.sections:
        if section.start <= start < section.end:
            return section.title
        overlap = min(chunk_end, section.end) - max(start, section.start)
        if overlap > best_overlap:
            best_overlap = overlap
            best_title = section.title
    return best_title if best_overlap > 0 else ""


def _fold_text(text: object) -> str:
    normalized = unicodedata.normalize("NFKD", str(text or ""))
    ascii_text = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return ascii_text.casefold()


def _front_matter_reason(item: Dict[str, Any]) -> str:
    title = str(item.get("section_title") or "")
    text = str(item.get("text") or "")
    title_folded = _fold_text(title)
    text_head = _fold_text(text[:1400])
    first_lines = "\n".join(text.splitlines()[:12])
    first_lines_folded = _fold_text(first_lines)
    normalized_title = title_folded.strip()

    if normalized_title in {"resumo", "abstract"}:
        return ""

    if FRONT_MATTER_TITLE_RE.search(title_folded):
        return f"front_matter_section_title:{title or '(untitled)'}"

    if "palavras-chave" in text[:500].casefold() or "palavras chave" in text_head:
        return "front_matter_keywords"
    if "keywords" in text_head[:500] and "abstract" in text_head[:500]:
        return "front_matter_keywords"
    if (
        ("indice de figuras" in text_head or "indice de tabelas" in text_head)
        or ("lista de figuras" in text_head or "lista de tabelas" in text_head)
    ):
        return "front_matter_index_or_list"

    title_page_signals = sum(
        signal in first_lines_folded
        for signal in (
            "dissertacao no ambito",
            "dissertacao apresentada",
            "orientada por",
            "orientador",
            "coorientador",
            "universidade de coimbra",
            "faculdade de ciencias",
            "mestrado em",
        )
    )
    has_content_header = any(
        header in first_lines_folded
        for header in (
            "## resumo",
            "# resumo",
            "## abstract",
            "# abstract",
            "## introducao",
            "# introducao",
            "## conclus",
            "# conclus",
        )
    )
    if title_page_signals >= 3 and not has_content_header:
        return "front_matter_title_page"

    return ""


def _filter_front_matter_evidence(
    evidence: List[Dict[str, Any]],
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    kept: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    for item in evidence:
        reason = _front_matter_reason(item)
        if reason:
            removed.append({
                "source_doc_id": item.get("source_doc_id"),
                "chunk_id": item.get("chunk_id"),
                "section_title": item.get("section_title"),
                "score": item.get("score"),
                "reason": reason,
            })
            continue
        kept.append(item)
    return kept, removed


def _strip_code_fences(text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "",
                     str(text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _extract_json_block(text: str) -> str:
    stripped = _strip_code_fences(text)
    start = None
    stack: List[str] = []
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


def _dedupe_texts(values: Iterable[str], *, limit: int) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for value in values:
        compact = " ".join(str(value or "").split())
        if not compact:
            continue
        key = compact.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(compact)
        if len(out) >= limit:
            break
    return out


def _source_title_rows(q: Dict, selected_doc_ids: List[str]) -> List[Dict[str, str]]:
    titles = q.get("source_doc_titles") if isinstance(
        q.get("source_doc_titles"), list) else []
    source_doc_ids = q.get("source_doc_ids") if isinstance(
        q.get("source_doc_ids"), list) else []
    title_by_doc_id = {
        str(doc_id): str(titles[idx]).strip()
        for idx, doc_id in enumerate(source_doc_ids)
        if idx < len(titles) and str(titles[idx]).strip()
    }
    return [
        {
            "source_doc_id": doc_id,
            "title": title_by_doc_id.get(doc_id, ""),
        }
        for doc_id in selected_doc_ids
    ]


def _build_hybrid_query_prompt(
    q: Dict,
    selected_doc_ids: List[str],
    *,
    min_queries: int,
    max_queries: int,
) -> str:
    title_rows = _source_title_rows(q, selected_doc_ids)
    titles_text = "\n".join(
        f"- {row['source_doc_id']}: {row['title'] or '(sem titulo)'}"
        for row in title_rows
    )
    return f"""\
Cria entre {min_queries} e {max_queries} consultas de recuperação para encontrar evidência.

Alegação:
{q.get("claim") or "(sem alegação)"}

Pergunta:
{q.get("question") or ""}

Cluster:
{q.get("cluster_label") or q.get("cluster_id") or "(sem rótulo)"}

Documentos disponíveis:
{titles_text or "(sem títulos disponíveis)"}

Devolve apenas JSON:
{{"queries": ["consulta 1", "consulta 2"]}}
"""


def _normalize_query_payload(parsed: Any) -> List[str]:
    if isinstance(parsed, dict):
        raw_queries = parsed.get("queries")
    else:
        raw_queries = parsed

    if not isinstance(raw_queries, list):
        return []

    queries: List[str] = []
    for item in raw_queries:
        if isinstance(item, str):
            queries.append(item)
        elif isinstance(item, dict):
            query = item.get("query") or item.get("consulta")
            if query:
                queries.append(str(query))
    return queries


def _fallback_hybrid_queries(q: Dict, selected_doc_ids: List[str]) -> List[str]:
    title_rows = _source_title_rows(q, selected_doc_ids)
    title_text = "; ".join(row["title"] for row in title_rows if row["title"])
    return [
        str(q.get("question") or ""),
        str(q.get("claim") or ""),
        " ".join(
            part for part in [
                str(q.get("cluster_label") or q.get("cluster_id") or ""),
                title_text,
            ]
            if part
        ),
    ]


def _generate_hybrid_queries(
    q: Dict,
    selected_doc_ids: List[str],
    *,
    model_base_url: str,
    model_name: str,
    top_p: float,
    min_p: float,
    repetition_penalty: float,
    reasoning_effort: Optional[str],
    extra_body: Optional[Dict[str, Any]],
    min_queries: int,
    max_queries: int,
) -> tuple[List[str], Dict[str, Any]]:
    min_queries = max(1, min_queries)
    max_queries = max(min_queries, max_queries)
    trace: Dict[str, Any] = {
        "min_queries": min_queries,
        "max_queries": max_queries,
        "generated_queries": [],
        "fallback_used": False,
        "error": None,
        "raw_output": "",
    }

    prompt = _build_hybrid_query_prompt(
        q,
        selected_doc_ids,
        min_queries=min_queries,
        max_queries=max_queries,
    )

    generated: List[str] = []
    try:
        client = VLLMClient(
            base_url=model_base_url,
            api_key=os.getenv("OPENAI_API_KEY", "EMPTY"),
        )
        raw = client.generate_text(
            model=model_name,
            messages=[
                {"role": "system", "content": HYBRID_QUERY_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            max_tokens=768,
            reasoning_effort=reasoning_effort,
            extra_body=extra_body,
        )
        trace["raw_output"] = raw
        json_block = _extract_json_block(raw)
        parsed = json.loads(json_block) if json_block else None
        generated = _normalize_query_payload(parsed)
    except Exception as exc:
        trace["error"] = str(exc)

    fallback = _fallback_hybrid_queries(q, selected_doc_ids)
    queries = _dedupe_texts(
        [str(q.get("question") or ""), *generated, *fallback],
        limit=max_queries,
    )
    if len(queries) < min_queries:
        trace["fallback_used"] = True
    elif not generated:
        trace["fallback_used"] = True

    trace["generated_queries"] = generated
    trace["final_queries"] = queries
    return queries, trace


def _dedupe_cluster_evidence(evidence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_key: Dict[tuple[str, str], Dict[str, Any]] = {}
    for item in evidence:
        key = (
            str(item.get("source_doc_id") or ""),
            str(item.get("chunk_id") or ""),
        )
        existing = by_key.get(key)
        query_record = {
            "query": item.get("query"),
            "query_rank": item.get("query_rank"),
            "rank": item.get("rank"),
            "score": item.get("score"),
        }
        if existing is None:
            copied = dict(item)
            copied["matched_queries"] = [query_record]
            by_key[key] = copied
            continue

        existing.setdefault("matched_queries", []).append(query_record)
        if float(item.get("score") or 0.0) > float(existing.get("score") or 0.0):
            best_fields = {
                "score": item.get("score"),
                "query": item.get("query"),
                "query_rank": item.get("query_rank"),
                "rank": item.get("rank"),
                "retrieval_method": item.get("retrieval_method"),
            }
            existing.update(best_fields)
        existing["query_match_count"] = len(existing.get("matched_queries", []))

    for item in by_key.values():
        item["query_match_count"] = len(item.get("matched_queries", []))
    return list(by_key.values())


def _select_cluster_evidence(
    evidence: List[Dict[str, Any]],
    *,
    max_evidence_items: int,
    min_distinct_docs: int,
) -> List[Dict[str, Any]]:
    if max_evidence_items <= 0:
        return []

    ranked = sorted(
        evidence,
        key=lambda item: (
            -float(item.get("score") or 0.0),
            -int(item.get("query_match_count") or 0),
            int(item.get("doc_rank") or 0),
            int(item.get("rank") or 0),
        ),
    )

    selected: List[Dict[str, Any]] = []
    selected_keys: set[tuple[str, str]] = set()
    selected_doc_ids: set[str] = set()

    for item in ranked:
        if len(selected_doc_ids) >= min_distinct_docs:
            break
        source_doc_id = str(item.get("source_doc_id") or "")
        if source_doc_id in selected_doc_ids:
            continue
        key = (str(item.get("source_doc_id") or ""),
               str(item.get("chunk_id") or ""))
        if key in selected_keys:
            continue
        selected.append(item)
        selected_keys.add(key)
        selected_doc_ids.add(key[0])
        if len(selected) >= max_evidence_items:
            return selected

    for item in ranked:
        if len(selected) >= max_evidence_items:
            break
        key = (str(item.get("source_doc_id") or ""),
               str(item.get("chunk_id") or ""))
        if key in selected_keys:
            continue
        selected.append(item)
        selected_keys.add(key)

    return selected


def _process_cluster_question_deterministic(
    q: Dict,
    corpus: Dict[str, str],
    *,
    index_cache: Dict[tuple, tuple],
    index_build_locks: Dict[tuple, threading.Lock],
    cache_lock: threading.Lock,
    embedding_model: str,
    embedding_device: str | None,
    top_k_per_doc: int,
    max_cluster_docs: int,
    max_evidence_items: int,
    min_distinct_docs: int,
) -> Dict:
    source_doc_ids = [
        str(doc_id).strip()
        for doc_id in q.get("source_doc_ids", [])
        if str(doc_id).strip()
    ]
    selected_doc_ids = (
        source_doc_ids[:max_cluster_docs]
        if max_cluster_docs > 0
        else source_doc_ids
    )

    trace: Dict[str, Any] = {
        "retrieval_mode": "deterministic_cluster",
        "source_doc_ids": source_doc_ids,
        "selected_doc_ids": selected_doc_ids,
        "selection_policy": "registry_order_first_n",
        "top_k_per_doc": top_k_per_doc,
        "max_evidence_items": max_evidence_items,
        "min_distinct_docs_preference": min_distinct_docs,
        "embedding_model": embedding_model,
        "embedding_device_requested": embedding_device or "auto",
        "doc_results": [],
    }

    evidence: List[Dict[str, Any]] = []
    missing_doc_ids: List[str] = []
    doc_errors: Dict[str, str] = {}

    for doc_rank, source_doc_id in enumerate(selected_doc_ids, start=1):
        doc_text = corpus.get(source_doc_id)
        if not doc_text:
            missing_doc_ids.append(source_doc_id)
            continue

        try:
            art_idx, sec_idx = _get_or_build_index(
                source_doc_id,
                doc_text,
                "both",
                index_cache,
                index_build_locks,
                cache_lock,
                embedding_model=embedding_model,
                embedding_device=embedding_device,
            )
            if not art_idx:
                raise RuntimeError("ArticleIndex was not built")

            hits = art_idx.search(q["question"], top_k=top_k_per_doc)
            trace["doc_results"].append({
                "source_doc_id": source_doc_id,
                "doc_rank": doc_rank,
                "embedding_device": getattr(art_idx, "device", None),
                "hits": len(hits),
            })
            for rank, hit in enumerate(hits, start=1):
                evidence.append({
                    "source_doc_id": source_doc_id,
                    "chunk_id": hit.get("chunk_id"),
                    "section_title": _section_title_for_chunk(
                        sec_idx, hit.get("start"), hit.get("end")
                    ),
                    "text": hit.get("text", ""),
                    "score": hit.get("score"),
                    "rank": rank,
                    "doc_rank": doc_rank,
                    "start": hit.get("start"),
                    "end": hit.get("end"),
                    "retrieval_method": "embedding_chunk_with_section_metadata",
                })
        except Exception as exc:
            doc_errors[source_doc_id] = str(exc)
            log.error("Cluster retrieval failed for %s/%s: %s",
                      q.get("question_id", ""), source_doc_id, exc)

    filtered_evidence, front_matter_removed = _filter_front_matter_evidence(
        evidence)
    selection_pool = filtered_evidence if filtered_evidence else evidence
    selected_evidence = _select_cluster_evidence(
        selection_pool,
        max_evidence_items=max_evidence_items,
        min_distinct_docs=min_distinct_docs,
    )
    distinct_docs = sorted({
        str(item.get("source_doc_id") or "")
        for item in selected_evidence
        if item.get("source_doc_id")
    })

    error_parts: List[str] = []
    if missing_doc_ids:
        error_parts.append("missing source docs: " + ", ".join(missing_doc_ids))
    if doc_errors:
        error_parts.append("doc retrieval errors: " + json.dumps(
            doc_errors, ensure_ascii=False))
    if not selected_evidence:
        error_parts.append("no evidence retrieved")

    trace["missing_doc_ids"] = missing_doc_ids
    trace["doc_errors"] = doc_errors
    trace["candidate_evidence_count"] = len(evidence)
    trace["front_matter_filtered_count"] = len(front_matter_removed)
    trace["front_matter_filtered"] = front_matter_removed[:50]
    trace["front_matter_filter_fallback_used"] = not filtered_evidence and bool(evidence)
    trace["retrieved_evidence_count"] = len(selected_evidence)
    trace["distinct_source_doc_ids"] = distinct_docs

    return {
        "question_id": q.get("question_id", ""),
        "doc_id": q["doc_id"],
        "source_type": q.get("source_type", ""),
        "source_doc_ids": source_doc_ids,
        "mode": "cluster_rag",
        "answer": None,
        "error": "; ".join(error_parts) if error_parts else None,
        "messages": [trace],
        "retrieved_evidence": selected_evidence,
    }


def _process_cluster_question_hybrid(
    q: Dict,
    corpus: Dict[str, str],
    *,
    index_cache: Dict[tuple, tuple],
    index_build_locks: Dict[tuple, threading.Lock],
    cache_lock: threading.Lock,
    model_base_url: str,
    model_name: str,
    top_p: float,
    min_p: float,
    repetition_penalty: float,
    reasoning_effort: Optional[str],
    extra_body: Optional[Dict[str, Any]],
    embedding_model: str,
    embedding_device: str | None,
    top_k_per_doc: int,
    max_cluster_docs: int,
    max_evidence_items: int,
    min_distinct_docs: int,
    min_queries: int,
    max_queries: int,
) -> Dict:
    source_doc_ids = [
        str(doc_id).strip()
        for doc_id in q.get("source_doc_ids", [])
        if str(doc_id).strip()
    ]
    selected_doc_ids = (
        source_doc_ids[:max_cluster_docs]
        if max_cluster_docs > 0
        else source_doc_ids
    )

    queries, query_trace = _generate_hybrid_queries(
        q,
        selected_doc_ids,
        model_base_url=model_base_url,
        model_name=model_name,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        reasoning_effort=reasoning_effort,
        extra_body=extra_body,
        min_queries=min_queries,
        max_queries=max_queries,
    )

    trace: Dict[str, Any] = {
        "retrieval_mode": "hybrid_cluster",
        "source_doc_ids": source_doc_ids,
        "selected_doc_ids": selected_doc_ids,
        "selection_policy": "registry_order_first_n",
        "top_k_per_doc": top_k_per_doc,
        "max_evidence_items": max_evidence_items,
        "min_distinct_docs_preference": min_distinct_docs,
        "embedding_model": embedding_model,
        "embedding_device_requested": embedding_device or "auto",
        "query_generation": query_trace,
        "doc_results": [],
    }

    evidence: List[Dict[str, Any]] = []
    missing_doc_ids: List[str] = []
    doc_errors: Dict[str, str] = {}

    for doc_rank, source_doc_id in enumerate(selected_doc_ids, start=1):
        doc_text = corpus.get(source_doc_id)
        if not doc_text:
            missing_doc_ids.append(source_doc_id)
            continue

        doc_result: Dict[str, Any] = {
            "source_doc_id": source_doc_id,
            "doc_rank": doc_rank,
            "embedding_device": None,
            "query_results": [],
        }
        try:
            art_idx, sec_idx = _get_or_build_index(
                source_doc_id,
                doc_text,
                "both",
                index_cache,
                index_build_locks,
                cache_lock,
                embedding_model=embedding_model,
                embedding_device=embedding_device,
            )
            if not art_idx:
                raise RuntimeError("ArticleIndex was not built")
            doc_result["embedding_device"] = getattr(art_idx, "device", None)

            for query_rank, query in enumerate(queries, start=1):
                hits = art_idx.search(query, top_k=top_k_per_doc)
                doc_result["query_results"].append({
                    "query_rank": query_rank,
                    "query": query,
                    "hits": len(hits),
                })
                for rank, hit in enumerate(hits, start=1):
                    evidence.append({
                        "source_doc_id": source_doc_id,
                        "chunk_id": hit.get("chunk_id"),
                        "section_title": _section_title_for_chunk(
                            sec_idx, hit.get("start"), hit.get("end")
                        ),
                        "text": hit.get("text", ""),
                        "score": hit.get("score"),
                        "rank": rank,
                        "doc_rank": doc_rank,
                        "query": query,
                        "query_rank": query_rank,
                        "start": hit.get("start"),
                        "end": hit.get("end"),
                        "retrieval_method": "hybrid_expanded_embedding_chunk_with_section_metadata",
                    })
            trace["doc_results"].append(doc_result)
        except Exception as exc:
            doc_errors[source_doc_id] = str(exc)
            log.error("Hybrid cluster retrieval failed for %s/%s: %s",
                      q.get("question_id", ""), source_doc_id, exc)

    deduped_evidence = _dedupe_cluster_evidence(evidence)
    filtered_evidence, front_matter_removed = _filter_front_matter_evidence(
        deduped_evidence)
    selection_pool = filtered_evidence if filtered_evidence else deduped_evidence
    selected_evidence = _select_cluster_evidence(
        selection_pool,
        max_evidence_items=max_evidence_items,
        min_distinct_docs=min_distinct_docs,
    )
    distinct_docs = sorted({
        str(item.get("source_doc_id") or "")
        for item in selected_evidence
        if item.get("source_doc_id")
    })

    error_parts: List[str] = []
    if missing_doc_ids:
        error_parts.append("missing source docs: " + ", ".join(missing_doc_ids))
    if doc_errors:
        error_parts.append("doc retrieval errors: " + json.dumps(
            doc_errors, ensure_ascii=False))
    if not selected_evidence:
        error_parts.append("no evidence retrieved")

    trace["missing_doc_ids"] = missing_doc_ids
    trace["doc_errors"] = doc_errors
    trace["candidate_evidence_count"] = len(evidence)
    trace["deduped_evidence_count"] = len(deduped_evidence)
    trace["front_matter_filtered_count"] = len(front_matter_removed)
    trace["front_matter_filtered"] = front_matter_removed[:50]
    trace["front_matter_filter_fallback_used"] = (
        not filtered_evidence and bool(deduped_evidence)
    )
    trace["retrieved_evidence_count"] = len(selected_evidence)
    trace["distinct_source_doc_ids"] = distinct_docs

    return {
        "question_id": q.get("question_id", ""),
        "doc_id": q["doc_id"],
        "source_type": q.get("source_type", ""),
        "source_doc_ids": source_doc_ids,
        "mode": "cluster_hybrid",
        "answer": None,
        "error": "; ".join(error_parts) if error_parts else None,
        "messages": [trace],
        "retrieved_evidence": selected_evidence,
    }


def _get_or_build_index(
    doc_id: str,
    doc_text: str,
    mode: str,
    index_cache: Dict[tuple, tuple],
    index_build_locks: Dict[tuple, threading.Lock],
    cache_lock: threading.Lock,
    *,
    embedding_model: str | None = None,
    embedding_device: str | None = None,
) -> tuple[ArticleIndex | None, SectionIndex | None]:
    """Return (ArticleIndex, SectionIndex) for a doc, building once lazily."""
    cache_key = (
        doc_id,
        mode,
        embedding_model or DEFAULT_EMBED_MODEL,
        embedding_device or "auto",
    )
    with cache_lock:
        if cache_key in index_cache:
            return index_cache[cache_key]
        build_lock = index_build_locks.get(cache_key)
        if build_lock is None:
            build_lock = threading.Lock()
            index_build_locks[cache_key] = build_lock

    with build_lock:
        with cache_lock:
            if cache_key in index_cache:
                return index_cache[cache_key]

        log.debug("[%s] Building index for doc %s (%d chars)",
                  mode, doc_id, len(doc_text))
        art_index: ArticleIndex | None = None
        sec_index: SectionIndex | None = None
        if mode in ("rag", "both"):
            art_index = ArticleIndex(
                doc_text,
                embed_model_name=embedding_model or DEFAULT_EMBED_MODEL,
                embed_device=embedding_device,
            )
        if mode in ("sections", "both"):
            sec_index = SectionIndex(doc_text)
        with cache_lock:
            index_cache[cache_key] = (art_index, sec_index)
        return art_index, sec_index
    # Build outside the lock (can be expensive); race is harmless — last write wins
    log.debug("[%s] Building index for doc %s (%d chars)",
              mode, doc_id, len(doc_text))
    art_index: ArticleIndex | None = None
    sec_index: SectionIndex | None = None
    if mode in ("rag", "both"):
        art_index = ArticleIndex(
            doc_text,
            embed_model_name=embedding_model or DEFAULT_EMBED_MODEL,
            embed_device=embedding_device,
        )
    if mode in ("sections", "both"):
        sec_index = SectionIndex(doc_text)
    with cache_lock:
        index_cache[cache_key] = (art_index, sec_index)
    return art_index, sec_index


def _run_batch(
    *,
    claims_questions_path: Path,
    parquet_path: Path,
    mode: str,
    model_base_url: str,
    model_name: str,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
    presence_penalty: float,
    repetition_penalty: float,
    max_tokens: int,
    reasoning_effort: Optional[str],
    extra_body: Optional[Dict[str, Any]],
    max_turns: int,
    output_path: Path,
    limit: int | None = None,
    concurrency: int = 4,
    cluster_retrieval_mode: str = DEFAULT_CLUSTER_RETRIEVAL_MODE,
    cluster_top_k_per_doc: int = DEFAULT_CLUSTER_TOP_K_PER_DOC,
    max_cluster_docs: int = DEFAULT_MAX_CLUSTER_DOCS,
    max_cluster_evidence_items: int = DEFAULT_MAX_CLUSTER_EVIDENCE_ITEMS,
    min_cluster_distinct_docs: int = DEFAULT_MIN_CLUSTER_DISTINCT_DOCS,
    cluster_hybrid_min_queries: int = DEFAULT_CLUSTER_HYBRID_MIN_QUERIES,
    cluster_hybrid_max_queries: int = DEFAULT_CLUSTER_HYBRID_MAX_QUERIES,
    embedding_model: str | None = None,
    embedding_device: str | None = None,
    resume_existing: bool = False,
    resume_retry_errors: bool = False,
) -> None:
    records = _load_claims_questions(claims_questions_path)
    flat = _flatten_questions(records)
    if limit:
        flat = flat[:limit]

    existing_question_ids: set[str] = set()
    skipped_existing = 0
    if resume_existing:
        existing_question_ids = _load_resume_question_ids(
            output_path,
            retry_errors=resume_retry_errors,
        )
        if existing_question_ids:
            before_resume_filter = len(flat)
            flat = [
                q for q in flat
                if str(q.get("question_id") or "").strip() not in existing_question_ids
            ]
            skipped_existing = before_resume_filter - len(flat)
            log.info(
                "Resume enabled: skipping %d existing question_ids from %s",
                skipped_existing,
                output_path,
            )

    log.info(
        "Loaded %d questions to process (limit=%s, resume_existing=%s, existing=%d)",
        len(flat),
        limit,
        resume_existing,
        len(existing_question_ids),
    )

    corpus = _load_corpus_texts(parquet_path)
    log.info("Corpus has %d documents", len(corpus))

    total_answered = 0
    total_errors = 0
    total_missing = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_mode = "a" if resume_existing and output_path.exists() else "w"
    fh = output_path.open(output_mode, encoding="utf-8")

    def _write_record(record: Dict) -> None:
        with _write_lock:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    # Thread-safe lazy index cache shared across all workers
    index_cache: Dict[tuple, tuple] = {}
    index_build_locks: Dict[tuple, threading.Lock] = {}
    cache_lock = threading.Lock()

    # Separate missing docs first so they don't occupy worker slots
    valid_questions: List[Dict] = []
    for q in flat:
        doc_text = _resolve_question_doc_text(q, corpus)
        if not doc_text:
            _write_record({
                "question_id": q.get("question_id", ""),
                "doc_id": q["doc_id"],
                "error": "Documento em falta no parquet",
            })
            total_missing += 1
        else:
            valid_questions.append(q)

    log.info(
        "Scheduling %d questions across all docs (concurrency=%d, %d missing)",
        len(valid_questions), concurrency, total_missing,
    )

    def _worker(q: Dict) -> Dict:
        if (
            q.get("source_type") == "document_cluster"
            and cluster_retrieval_mode in {"deterministic", "hybrid", "scientific_hybrid"}
        ):
            if cluster_retrieval_mode in {"hybrid", "scientific_hybrid"}:
                return _process_cluster_question_hybrid(
                    q,
                    corpus,
                    index_cache=index_cache,
                    index_build_locks=index_build_locks,
                    cache_lock=cache_lock,
                    model_base_url=model_base_url,
                    model_name=model_name,
                    top_p=top_p,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    reasoning_effort=reasoning_effort,
                    extra_body=extra_body,
                    embedding_model=embedding_model or DEFAULT_EMBED_MODEL,
                    embedding_device=embedding_device,
                    top_k_per_doc=cluster_top_k_per_doc,
                    max_cluster_docs=max_cluster_docs,
                    max_evidence_items=max_cluster_evidence_items,
                    min_distinct_docs=min_cluster_distinct_docs,
                    min_queries=cluster_hybrid_min_queries,
                    max_queries=cluster_hybrid_max_queries,
                )
            return _process_cluster_question_deterministic(
                q,
                corpus,
                index_cache=index_cache,
                index_build_locks=index_build_locks,
                cache_lock=cache_lock,
                embedding_model=embedding_model or DEFAULT_EMBED_MODEL,
                embedding_device=embedding_device,
                top_k_per_doc=cluster_top_k_per_doc,
                max_cluster_docs=max_cluster_docs,
                max_evidence_items=max_cluster_evidence_items,
                min_distinct_docs=min_cluster_distinct_docs,
            )

        doc_text = _resolve_question_doc_text(q, corpus)
        art_idx, sec_idx = _get_or_build_index(
            q["doc_id"], doc_text, mode, index_cache, index_build_locks, cache_lock,
            embedding_model=embedding_model,
            embedding_device=embedding_device,
        )
        return _process_single_question(
            q, art_idx, sec_idx, mode,
            model_base_url, model_name,
            temperature, top_k, top_p, min_p,
            presence_penalty, repetition_penalty,
            max_tokens, reasoning_effort, extra_body,
            max_turns,
        )

    with cf.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(_worker, q): q for q in valid_questions
        }
        for future in cf.as_completed(futures):
            q = futures[future]
            try:
                record = future.result()
            except Exception as exc:
                log.error("Unhandled error for '%s': %s",
                          q["question"][:80], exc)
                record = {
                    "question_id": q.get("question_id", ""),
                    "doc_id": q["doc_id"],
                    "answer": None,
                    "error": str(exc),
                }

            _write_record(record)
            if record.get("error"):
                total_errors += 1
            else:
                total_answered += 1

            log.info(
                "Progress: %d done, %d errors, %d missing | last Q: %s",
                total_answered, total_errors, total_missing,
                q["question"][:60],
            )

    fh.close()

    summary = {
        "questions_processed": total_answered,
        "errors": total_errors,
        "missing_documents": total_missing,
        "skipped_existing": skipped_existing,
        "resume_existing": resume_existing,
        "output_path": str(output_path),
    }
    log.info("Batch concluído: %s", json.dumps(summary, ensure_ascii=False))
    print("Batch concluído:", json.dumps(summary, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Agente RAG para recuperar passagens de evidência com vLLM."
    )
    parser.add_argument(
        "--mode",
        choices=("rag", "sections"),
        default="rag",
        help="Modo de recuperação: 'rag' (pesquisa por embeddings) ou 'sections' (índice de secções).",
    )
    parser.add_argument(
        "--document-path",
        help="Caminho para o texto principal (ficheiro .txt ou .md).",
    )
    parser.add_argument("--question", help="Questão a responder.")
    parser.add_argument(
        "--claims-questions-jsonl",
        help="JSONL com claims e lista de perguntas (ex.: output/EngTec_25_02_26/final.claims_questions.jsonl).",
    )
    parser.add_argument(
        "--parquet-path",
        help="Parquet com o texto completo (ex.: output/EngTec_25_02_26/final.parquet).",
    )
    parser.add_argument(
        "--output-path",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Destino JSONL para respostas em modo batch.",
    )
    parser.add_argument(
        "--model-base-url",
        default=MODEL_BASE_URL,
        help="Endpoint OpenAI-compatible exposto pelo vLLM.",
    )
    parser.add_argument(
        "--model-name",
        default=MODEL_NAME,
        help="Nome do modelo carregado pelo vLLM.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="Temperatura para a geração da resposta final.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=DEFAULT_TOP_P,
        dest="top_p",
        help="Top-p (nucleus) sampling para o modelo.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Número de passagens recuperadas por pesquisa.",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=DEFAULT_MIN_P,
        dest="min_p",
        help="Parâmetro min_p suportado pelo vLLM.",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=DEFAULT_PRESENCE_PENALTY,
        dest="presence_penalty",
        help="Presence penalty (OpenAI/vLLM).",
    )
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=DEFAULT_REPETITION_PENALTY,
        dest="repetition_penalty",
        help="Repetition penalty (vLLM).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum tokens generated per assistant turn.",
    )
    parser.add_argument(
        "--extra-body",
        default=None,
        help="Optional JSON object forwarded to vLLM as extra_body.",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["high", "max"],
        help="Optional reasoning effort for providers such as DeepSeek.",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=8,
        help="Número máximo de turnos de ferramenta por pergunta.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Opcional: limitar número de perguntas processadas em batch (omitir para sem limite).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Número de perguntas processadas em paralelo (global, entre documentos).",
    )

    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Append to output_path and skip question_id values already present there.",
    )
    parser.add_argument(
        "--resume-retry-errors",
        action="store_true",
        help="With --resume-existing, retry existing rows that contain an error field.",
    )

    parser.add_argument(
        "--cluster-retrieval-mode",
        choices=("synthetic", "deterministic", "hybrid", "scientific_hybrid"),
        default=DEFAULT_CLUSTER_RETRIEVAL_MODE,
        help="Tratamento de perguntas document_cluster.",
    )
    parser.add_argument(
        "--cluster-top-k-per-doc",
        type=int,
        default=DEFAULT_CLUSTER_TOP_K_PER_DOC,
        help="Passagens por source_doc_id no modo cluster deterministico.",
    )
    parser.add_argument(
        "--max-cluster-docs",
        type=int,
        default=DEFAULT_MAX_CLUSTER_DOCS,
        help="Maximo de source_doc_ids por cluster; 0 consulta todos.",
    )
    parser.add_argument(
        "--max-cluster-evidence-items",
        type=int,
        default=DEFAULT_MAX_CLUSTER_EVIDENCE_ITEMS,
        help="Maximo de evidencias por pergunta de cluster.",
    )
    parser.add_argument(
        "--min-cluster-distinct-docs",
        type=int,
        default=DEFAULT_MIN_CLUSTER_DISTINCT_DOCS,
        help="Preferencia de diversidade documental para clusters.",
    )
    parser.add_argument(
        "--cluster-hybrid-min-queries",
        type=int,
        default=DEFAULT_CLUSTER_HYBRID_MIN_QUERIES,
        help="Numero minimo de consultas geradas no modo cluster hybrid.",
    )
    parser.add_argument(
        "--cluster-hybrid-max-queries",
        type=int,
        default=DEFAULT_CLUSTER_HYBRID_MAX_QUERIES,
        help="Numero maximo de consultas geradas no modo cluster hybrid.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBED_MODEL,
        help="Modelo SentenceTransformers usado por ArticleIndex.",
    )
    parser.add_argument(
        "--embedding-device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Dispositivo usado por ArticleIndex; 'auto' escolhe cuda/mps/cpu.",
    )

    args = parser.parse_args()

    extra_body: Optional[Dict[str, Any]] = None
    if args.extra_body is not None:
        try:
            parsed_extra_body = json.loads(args.extra_body)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid --extra-body JSON: {exc}")
        if not isinstance(parsed_extra_body, dict):
            raise SystemExit("--extra-body must decode to a JSON object")
        extra_body = parsed_extra_body

    # Batch mode if claims/questions JSONL is provided
    if args.claims_questions_jsonl and args.parquet_path:
        _run_batch(
            claims_questions_path=Path(args.claims_questions_jsonl),
            parquet_path=Path(args.parquet_path),
            mode=args.mode,
            model_base_url=args.model_base_url,
            model_name=args.model_name,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            min_p=args.min_p,
            presence_penalty=args.presence_penalty,
            repetition_penalty=args.repetition_penalty,
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort,
            extra_body=extra_body,
            max_turns=args.max_turns,
            output_path=Path(args.output_path),
            limit=args.limit,
            concurrency=args.concurrency,
            cluster_retrieval_mode=args.cluster_retrieval_mode,
            cluster_top_k_per_doc=args.cluster_top_k_per_doc,
            max_cluster_docs=args.max_cluster_docs,
            max_cluster_evidence_items=args.max_cluster_evidence_items,
            min_cluster_distinct_docs=args.min_cluster_distinct_docs,
            cluster_hybrid_min_queries=args.cluster_hybrid_min_queries,
            cluster_hybrid_max_queries=args.cluster_hybrid_max_queries,
            embedding_model=args.embedding_model,
            embedding_device=None if args.embedding_device == "auto" else args.embedding_device,
            resume_existing=args.resume_existing,
            resume_retry_errors=args.resume_retry_errors,
        )
        return

    # Single question mode (default)
    if not args.document_path or not args.question:
        raise SystemExit(
            "Fornece --document-path e --question ou usa o modo batch.")

    document_text = _load_text(Path(args.document_path))

    agent = AgenticRetriever(
        document_text=document_text,
        mode=args.mode,
        model_base_url=args.model_base_url,
        model_name=args.model_name,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        embedding_model=args.embedding_model,
        embedding_device=None if args.embedding_device == "auto" else args.embedding_device,
        extra_body=extra_body,
    )

    result = agent.ask(args.question, max_turns=args.max_turns)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
