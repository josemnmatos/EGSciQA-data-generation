from __future__ import annotations

import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
log = logging.getLogger(__name__)


# Keep one embedding model per (model_name, device) to avoid parallel downloads
# and initialization races when multiple worker threads start together.
_MODEL_CACHE: Dict[tuple[str, str], SentenceTransformer] = {}
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_ENCODE_LOCK = threading.Lock()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _pick_device() -> str:
    """Return cuda when available, otherwise cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_device(requested_device: str | None) -> str:
    if not requested_device or requested_device == "auto":
        return _pick_device()
    if requested_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested for embeddings, but torch.cuda.is_available() is false. "
            f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda}, "
            f"cuda_built={torch.backends.cuda.is_built()}, "
            f"device_count={torch.cuda.device_count()}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}. "
            "Use embedding_device=auto/cpu to allow fallback, or run this stage in a CUDA-visible environment "
            "with a compatible CUDA-enabled PyTorch build."
        )
    if requested_device == "mps" and not torch.backends.mps.is_available():
        log.warning(
            "MPS was requested for embeddings, but this PyTorch build cannot use MPS; falling back to CPU."
        )
        return "cpu"
    return requested_device


def _get_shared_model(model_name: str, device: str) -> SentenceTransformer:
    key = (model_name, device)
    with _MODEL_CACHE_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is None:
            log.info("Loading embedding model %s on %s", model_name, device)
            model = SentenceTransformer(model_name, device=device)
            _MODEL_CACHE[key] = model
            log.info("Loaded embedding model %s on %s", model_name, device)
    return model


_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)", re.MULTILINE)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Chunk:
    chunk_id: str
    text: str
    start: Optional[int]
    end: Optional[int]
    metadata: Dict


@dataclass
class Section:
    """A markdown section (header + body text)."""
    section_id: str
    title: str
    level: int
    start: int
    end: int
    body: str
    metadata: Dict = field(default_factory=dict)


# ===================================================================
# ArticleIndex  (RAG mode – embedding search)
# ===================================================================

class ArticleIndex:
    """Lightweight in-memory index for a single article/main text."""

    def __init__(
        self,
        text: str,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        embed_device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.text = text
        self.device = _resolve_device(embed_device)
        self.embed_model_name = embed_model_name
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
            length_function=len,
        )

        documents = self._splitter.create_documents([text])
        self.chunks: List[Chunk] = []
        for idx, doc in enumerate(documents):
            start = doc.metadata.get("start_index")
            end = start + len(doc.page_content) if start is not None else None
            self.chunks.append(
                Chunk(
                    chunk_id=f"chunk-{idx}",
                    text=doc.page_content,
                    start=start,
                    end=end,
                    metadata=doc.metadata,
                )
            )

        self.model = _get_shared_model(self.embed_model_name, self.device)
        log.info(
            "Encoding %d chunks with %s on %s",
            len(self.chunks),
            self.embed_model_name,
            self.device,
        )
        with _MODEL_ENCODE_LOCK:
            self.embeddings = self.model.encode(  # shape: (n_chunks, dim)
                [chunk.text for chunk in self.chunks],
                batch_size=batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        log.info("Encoded %d chunks", len(self.chunks))

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Return top_k most similar chunks with scores."""
        with _MODEL_ENCODE_LOCK:
            query_vec = self.model.encode(
                [query], normalize_embeddings=True, convert_to_numpy=True
            )[0]
        scores = np.dot(self.embeddings, query_vec)
        top_indices = np.argsort(-scores)[:top_k]
        hits: List[Dict] = []
        for i in top_indices:
            chunk = self.chunks[int(i)]
            hits.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "score": float(scores[int(i)]),
                    "text": chunk.text,
                    "start": chunk.start,
                    "end": chunk.end,
                }
            )
        return hits

    def get_chunk(self, chunk_id: str) -> Optional[Chunk]:
        return next((c for c in self.chunks if c.chunk_id == chunk_id), None)


# ===================================================================
# SectionIndex  (Sections mode – browse table-of-contents then read)
# ===================================================================

class SectionIndex:
    """Parse markdown headers and expose section-level retrieval."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.sections: List[Section] = self._parse_sections(text)

    # ---- internal parser ---------------------------------------------------

    @staticmethod
    def _parse_sections(text: str) -> List[Section]:
        """Extract sections from markdown headers.

        Each section spans from its header to the start of the next header
        (or end of document).
        """
        matches = list(_HEADER_RE.finditer(text))
        if not matches:
            # Fallback: treat the whole document as a single section
            return [
                Section(
                    section_id="section-0",
                    title="(documento completo)",
                    level=0,
                    start=0,
                    end=len(text),
                    body=text,
                )
            ]

        sections: List[Section] = []
        for idx, m in enumerate(matches):
            level = len(m.group(1))  # number of '#'
            title = m.group(2).strip()
            start = m.start()
            end = matches[idx + 1].start() if idx + \
                1 < len(matches) else len(text)
            body = text[start:end].strip()
            sections.append(
                Section(
                    section_id=f"section-{idx}",
                    title=title,
                    level=level,
                    start=start,
                    end=end,
                    body=body,
                )
            )
        return sections

    # ---- public API --------------------------------------------------------

    def list_sections(self) -> List[Dict]:
        """Return lightweight list of section titles and IDs."""
        return [
            {
                "section_id": s.section_id,
                "title": s.title,
                "level": s.level,
                "chars": len(s.body),
            }
            for s in self.sections
        ]

    def get_section(self, section_id: str) -> Optional[Section]:
        """Lookup section by its ID (e.g. section-3)."""
        return next(
            (s for s in self.sections if s.section_id == section_id), None
        )

    def get_section_by_title(self, title: str) -> Optional[Section]:
        """Fuzzy match by substring in the title."""
        title_lower = title.lower()
        for s in self.sections:
            if title_lower in s.title.lower():
                return s
        return None


# ===================================================================
# ToolRunner  (dispatches tool calls for both modes)
# ===================================================================

class ToolRunner:
    """Executes retrieval tools against an ArticleIndex and/or SectionIndex."""

    def __init__(
        self,
        index: ArticleIndex | None = None,
        section_index: SectionIndex | None = None,
    ) -> None:
        self.index = index
        self.section_index = section_index
        self._selected_section_ids: set[str] = set()

    # ---- RAG mode tools ----------------------------------------------------

    def procurar_no_artigo(self, texto_para_procura: str, top_k: int = 5) -> str:
        if not self.index:
            return "Erro: índice de embeddings não disponível neste modo."
        hits = self.index.search(texto_para_procura, top_k=top_k)
        return json.dumps(hits, ensure_ascii=False, indent=2)

    def ler_chunk(self, chunk_id: str) -> str:
        if not self.index:
            return "Erro: índice de embeddings não disponível neste modo."
        chunk = self.index.get_chunk(chunk_id)
        if not chunk:
            return (
                f"Nenhum chunk encontrado com id {chunk_id}. "
                "Usa um chunk_id devolvido por procurar_no_artigo."
            )
        payload = {
            "chunk_id": chunk.chunk_id,
            "text": chunk.text,
            "start": chunk.start,
            "end": chunk.end,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    # ---- Section mode tools ------------------------------------------------

    def listar_seccoes(self) -> str:
        if not self.section_index:
            return "Erro: índice de secções não disponível neste modo."
        sections = self.section_index.list_sections()
        return json.dumps(sections, ensure_ascii=False, indent=2)

    def ler_seccao(self, section_id: str) -> str:
        if not self.section_index:
            return "Erro: índice de secções não disponível neste modo."
        sec = self.section_index.get_section(section_id)
        if not sec:
            # Try fuzzy title match as fallback
            sec = self.section_index.get_section_by_title(section_id)
        if not sec:
            return (
                f"Secção '{section_id}' não encontrada. "
                "Usa um section_id devolvido por listar_seccoes (ex.: section-5)."
            )
        payload = {
            "section_id": sec.section_id,
            "title": sec.title,
            "chars": len(sec.body),
            "text": sec.body,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def selecionar_seccao(self, section_id: str, motivo: str = "") -> str:
        """Mark a section as explicitly selected evidence for the final answer."""
        if not self.section_index:
            return "Erro: índice de secções não disponível neste modo."

        sec = self.section_index.get_section(section_id)
        if not sec:
            sec = self.section_index.get_section_by_title(section_id)
        if not sec:
            return (
                f"Secção '{section_id}' não encontrada. "
                "Usa um section_id devolvido por listar_seccoes (ex.: section-5)."
            )

        already_selected = sec.section_id in self._selected_section_ids
        if not already_selected:
            self._selected_section_ids.add(sec.section_id)

        payload = {
            "selection_status": "already_selected" if already_selected else "selected",
            "reason": str(motivo).strip(),
            "section_id": sec.section_id,
            "title": sec.title,
            "chars": len(sec.body),
            "text": sec.body,
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)
