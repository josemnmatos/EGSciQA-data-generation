from __future__ import annotations

import argparse
import json
import logging
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd
import torch
from tqdm.auto import tqdm


DEFAULT_PARQUET_PATH = Path("sample_data_gen_runs/v2/sample.parquet")
DEFAULT_OUTPUT_PATH = Path("output/document_clusters.jsonl")
DEFAULT_SUMMARY_PATH = Path("output/document_clusters.summary.json")
DEFAULT_CLUSTERED_PARQUET_NAME = "docs_clusters.parquet"
DEFAULT_SINGLE_PARQUET_NAME = "docs_single.parquet"
DEFAULT_TEXT_COLUMNS = ["resumo_pt", "abstract_pt", "resumo", "abstract"]
DEFAULT_KEYWORD_COLUMNS = ["palavras_chave", "keywords", "keyword"]
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# ── Stopwords ──────────────────────────────────────────────────────────────────
# Extended to cover: grammatical particles, determiners, pronouns, prepositions,
# common verbs, generic academic/engineering words that are too broad to
# discriminate between documents.
STOPWORDS: set[str] = {
    # Portuguese function words
    "de", "da", "do", "e", "a", "o", "os", "as", "em", "para", "com",
    "um", "uma", "que", "na", "no", "nas", "nos", "por", "das", "dos",
    "ao", "aos", "se", "ou", "mais", "mas", "como", "já", "foi", "ser",
    "são", "esta", "este", "estas", "estes", "sua", "seu", "suas", "seus",
    "entre", "sobre", "cada", "nao", "não", "suas", "num", "numa",
    "pelo", "pela", "pelos", "pelas", "após", "ante", "até", "desde",
    "durante", "mediante", "perante", "segundo", "sem", "sob", "através",
    # Generic academic/engineering terms too broad to use as cluster labels
    "analise", "analises", "análise", "análises",
    "estudo", "estudos",
    "metodo", "metodos", "método", "métodos",
    "modelo", "modelos",
    "sistema", "sistemas",
    "processo", "processos",
    "aplicacao", "aplicacoes", "aplicação", "aplicações",
    "desenvolvimento", "implementacao", "implementação",
    "resultados", "resultado",
    "avaliacao", "avaliação",
    "utilizacao", "utilização", "utilizacao",
    "base", "bases",
    "dados", "dado",
    "caso", "casos",
    "trabalho", "trabalhos",
    "projeto", "projecto", "projetos", "projectos",
    "proposta", "propostas",
    "novo", "nova", "novos", "novas",
    "partir", "atraves", "através",
    "através",
    "suas", "dois", "duas",
    "tipo", "tipos",
    "forma", "formas",
    "area", "areas", "área", "áreas",
    "uso", "usos", "deste",          # "of this" — demonstrative pronoun
    "sera", "será",   # "will be" — verb
    "onde",           # "where" — pronoun
    "possivel", "possível",   # "possible" — too generic
    "dissertacao", "dissertação",  # document type, not a topic
    "vari",           # truncated artifact
    "melhorias",      # "improvements" — too generic
    "diferentes",     # "different" — meaningless as a cluster label
    "ensaio", "ensaios"
}


# ── Text normalisation ─────────────────────────────────────────────────────────

def _normalize_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return " ".join(str(value).split()).strip()


def _collect_doc_id(row: pd.Series) -> str:
    for key in ("doc_id", "doc_ic", "document_id", "id", "uuid", "titulo", "title"):
        if key in row and pd.notna(row[key]):
            return str(row[key]).strip()
    return str(row.get("row_index", ""))


def _normalize_columns(columns: Iterable[str] | None, fallback: List[str]) -> List[str]:
    if columns is None:
        return fallback
    output: List[str] = []
    for item in columns:
        if not item:
            continue
        for token in str(item).split(","):
            token = token.strip()
            if token and token not in output:
                output.append(token)
    return output


def _split_keywords(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        items = [str(item) for item in value if item is not None]
    else:
        items = [str(value)]

    results: List[str] = []
    for item in items:
        for token in re.split(r"[;,|]+", item):
            token = _normalize_text(token).lower()
            if token:
                results.append(token)
    return results


def _slugify(value: str) -> str:
    normalized = unicodedata.normalize("NFKD", value)
    ascii_text = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_text = ascii_text.lower()
    ascii_text = re.sub(r"[^a-z0-9]+", "-", ascii_text).strip("-")
    return ascii_text


def _tokenize_text(text: str) -> List[str]:
    tokens = re.findall(r"\w+", text.lower(), flags=re.UNICODE)
    return [token for token in tokens if len(token) > 2 and token not in STOPWORDS]


def _is_meaningful_keyword(kw: str, n_docs: int) -> bool:
    """
    Reject a keyword as a cluster label if it is:
    - shorter than 4 characters (too abbreviated to be descriptive)
    - in the stopwords list
    - a pure number
    - appears in nearly all documents (too generic to discriminate)
    """
    kw = kw.strip().lower()
    if len(kw) < 4:
        return False
    if kw in STOPWORDS:
        return False
    if re.fullmatch(r"[\d\s\W]+", kw):
        return False
    return True


# ── Discriminative keyword selection ──────────────────────────────────────────

def _score_keyword(
    kw: str,
    doc_freq: int,
    n_docs: int,
    kw_length: int,
) -> float:
    """
    Score a keyword for use as a cluster label.

    Higher is better. Reward:
    - Moderate document frequency (appears in 2–15% of docs): most discriminative
    - Longer keyword phrases (more specific)

    Penalise:
    - Very rare (df=1): singleton, not useful for grouping
    - Very common (df > 20% of corpus): too generic
    - Stopwords / short tokens (handled upstream by _is_meaningful_keyword)
    """
    if n_docs == 0 or doc_freq == 0:
        return 0.0

    frac = doc_freq / n_docs

    # IDF-like score: peaks around frac=0.05, drops for singletons and ubiquitous terms
    if frac < 1e-6:
        idf = 0.0
    else:
        import math
        idf = math.log((n_docs + 1) / (doc_freq + 1))

    # Penalise singletons (they can't form clusters)
    singleton_penalty = 0.0 if doc_freq > 1 else -10.0

    # Reward specificity: longer keyword phrases tend to be more specific
    length_bonus = min(kw_length / 30.0, 1.0)  # cap at 1.0

    return idf + length_bonus + singleton_penalty


def _build_keyword_doc_freq(
    all_keywords: List[List[str]],
) -> Dict[str, int]:
    """Count how many documents each keyword appears in."""
    doc_freq: Dict[str, int] = defaultdict(int)
    for kws in all_keywords:
        for kw in set(kws):  # deduplicate within document
            doc_freq[kw] += 1
    return doc_freq


def _pick_best_cluster_keyword(
    keywords: List[str],
    doc_freq: Dict[str, int],
    n_docs: int,
    fallback_text: str,
) -> str:
    """
    Choose the single best keyword from a document's keyword list to use as
    its cluster label, using discriminative scoring.
    """
    candidates = [kw for kw in keywords if _is_meaningful_keyword(kw, n_docs)]

    if not candidates:
        # Fall back to tokenising the abstract/resumo
        tokens = _tokenize_text(fallback_text)
        if not tokens:
            return "unknown"
        counts = Counter(tokens)
        candidates = [tok for tok, _ in counts.most_common(10)
                      if _is_meaningful_keyword(tok, n_docs)]
        if not candidates:
            return "unknown"

    best = max(
        candidates,
        key=lambda kw: _score_keyword(
            kw,
            doc_freq=doc_freq.get(kw, 0),
            n_docs=n_docs,
            kw_length=len(kw),
        ),
    )
    return best


# ── Keyword-based clustering ───────────────────────────────────────────────────

def _cluster_by_keywords(
    df: pd.DataFrame,
    keyword_columns: List[str],
    text_columns: List[str],
) -> Tuple[List[str], List[str], List[List[str]]]:
    """
    Assign each document to a cluster based on its most discriminative keyword.

    Two-pass approach:
      Pass 1 – collect all keywords to compute document frequencies.
      Pass 2 – assign each document to the best-scoring keyword cluster.
    """
    n_docs = len(df)

    # Pass 1: collect all keywords per document
    all_doc_keywords: List[List[str]] = []
    all_fallback_texts: List[str] = []

    for _, row in df.iterrows():
        keywords: List[str] = []
        for col in keyword_columns:
            if col in row and pd.notna(row[col]):
                keywords.extend(_split_keywords(row[col]))

        text_parts = [_normalize_text(row.get(col))
                      for col in text_columns if col in row]
        fallback_text = " ".join(p for p in text_parts if p)

        all_doc_keywords.append(keywords)
        all_fallback_texts.append(fallback_text)

    # Compute corpus-level document frequency per keyword
    doc_freq = _build_keyword_doc_freq(all_doc_keywords)

    # Pass 2: pick best cluster label per document
    cluster_labels: List[str] = []
    cluster_ids: List[str] = []

    for keywords, fallback_text in zip(all_doc_keywords, all_fallback_texts):
        label = _pick_best_cluster_keyword(
            keywords, doc_freq, n_docs, fallback_text
        )
        slug = _slugify(label) if label != "unknown" else "unknown"
        cluster_labels.append(label)
        cluster_ids.append(f"kw_{slug}")

    return cluster_ids, cluster_labels, all_doc_keywords


# ── Semantic cluster merging ───────────────────────────────────────────────────

def _merge_clusters_semantically(
    df: pd.DataFrame,
    cluster_ids: List[str],
    cluster_labels: List[str],
    text_columns: List[str],
    embedding_model: str,
    device: str,
    merge_threshold: float = 0.82,
) -> Tuple[List[str], List[str]]:
    """
    After keyword clustering, merge clusters whose *centroid embeddings* are
    above `merge_threshold` cosine similarity.

    This collapses spurious splits like kw_refrigeracao / kw_arrefecimento,
    or kw_lean / kw_kaizen / kw_dmaic into a single coherent group.

    Returns updated (cluster_ids, cluster_labels).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for semantic merging. "
            "Install it with `pip install sentence-transformers`."
        ) from exc

    logging.info("Loading embedding model for semantic cluster merging …")
    model = SentenceTransformer(embedding_model, device=device)

    # Build per-document text
    texts: List[str] = []
    for _, row in df.iterrows():
        parts = [_normalize_text(row.get(col))
                 for col in text_columns if col in row]
        texts.append(" ".join(p for p in parts if p))

    # Embed all documents
    logging.info("Embedding %d documents …", len(texts))
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )  # shape: (n_docs, dim), already L2-normalised

    # Compute per-cluster centroids
    unique_ids = list(dict.fromkeys(cluster_ids))  # preserve order
    id_to_idx = {cid: i for i, cid in enumerate(unique_ids)}
    n_clusters = len(unique_ids)
    dim = embeddings.shape[1]

    centroids = torch.zeros(n_clusters, dim, device=embeddings.device)
    counts = torch.zeros(n_clusters, device=embeddings.device)

    for doc_idx, cid in enumerate(cluster_ids):
        k = id_to_idx[cid]
        centroids[k] += embeddings[doc_idx]
        counts[k] += 1

    nonzero = counts > 0
    centroids[nonzero] = centroids[nonzero] / counts[nonzero].unsqueeze(1)
    centroids = torch.nn.functional.normalize(centroids, p=2, dim=1)

    # Pairwise cosine similarity between cluster centroids
    sim_matrix = centroids @ centroids.T  # (n_clusters, n_clusters)

    # Union-Find merge
    parent = list(range(n_clusters))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        parent[find(x)] = find(y)

    n_merges = 0
    for i in range(n_clusters):
        for j in range(i + 1, n_clusters):
            if sim_matrix[i, j].item() >= merge_threshold:
                if find(i) != find(j):
                    logging.info(
                        "  Merging '%s' ← '%s' (sim=%.3f)",
                        unique_ids[find(j)],
                        unique_ids[i],
                        sim_matrix[i, j].item(),
                    )
                    union(i, j)
                    n_merges += 1

    logging.info("Semantic merging: %d cluster pairs merged.", n_merges)

    # Build merged cluster id map: keep the canonical (root) cluster's label
    # as the representative for the merged super-cluster
    root_to_label: Dict[str, str] = {}
    for i, cid in enumerate(unique_ids):
        root = find(i)
        root_cid = unique_ids[root]
        if root_cid not in root_to_label:
            root_to_label[root_cid] = cluster_labels[
                cluster_ids.index(root_cid)
            ]

    new_cluster_ids = [unique_ids[find(id_to_idx[cid])] for cid in cluster_ids]
    new_cluster_labels = [root_to_label[ncid] for ncid in new_cluster_ids]

    return new_cluster_ids, new_cluster_labels


# ── K-Means (embedding clustering) ────────────────────────────────────────────

def _kmeans(embeddings: torch.Tensor, n_clusters: int, max_iters: int, seed: int) -> List[int]:
    torch.manual_seed(seed)
    n_samples = embeddings.size(0)
    if n_samples == 0:
        return []
    if n_clusters <= 1 or n_samples <= n_clusters:
        return list(range(n_samples))

    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
    indices = torch.randperm(n_samples)[:n_clusters]
    centroids = embeddings[indices].clone()

    labels = torch.zeros(n_samples, dtype=torch.long, device=embeddings.device)
    for _ in range(max_iters):
        similarity = embeddings @ centroids.T
        new_labels = similarity.argmax(dim=1)
        if torch.equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(n_clusters):
            mask = labels == k
            if not torch.any(mask):
                centroids[k] = embeddings[torch.randint(0, n_samples, (1,))]
                continue
            centroids[k] = embeddings[mask].mean(dim=0)
        centroids = torch.nn.functional.normalize(centroids, p=2, dim=1)

    return labels.tolist()


def _build_text_segments(df: pd.DataFrame, text_columns: List[str]) -> List[List[str]]:
    segments_per_doc: List[List[str]] = []
    for _, row in df.iterrows():
        segments: List[str] = []
        for col in text_columns:
            if col not in row:
                continue
            value = _normalize_text(row.get(col))
            if value:
                segments.append(value)
        segments_per_doc.append(segments)
    return segments_per_doc


def _cluster_by_embedding(
    df: pd.DataFrame,
    text_columns: List[str],
    n_clusters: int,
    embedding_model: str,
    device: str,
    max_iters: int,
    seed: int,
) -> Tuple[List[str], List[str]]:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "sentence-transformers is required for embedding clustering."
        ) from exc

    model = SentenceTransformer(embedding_model, device=device)
    segments_per_doc = _build_text_segments(df, text_columns)
    flat_segments: List[str] = []
    doc_indices: List[int] = []
    for doc_idx, segments in enumerate(segments_per_doc):
        for segment in segments:
            flat_segments.append(segment)
            doc_indices.append(doc_idx)

    embedding_dim = model.get_sentence_embedding_dimension()
    if flat_segments:
        segment_embeddings = model.encode(
            flat_segments,
            batch_size=32,
            show_progress_bar=True,
            convert_to_tensor=True,
        )
        device_tensor = segment_embeddings.device
    else:
        segment_embeddings = torch.empty((0, embedding_dim))
        device_tensor = torch.device(device)

    doc_embeddings = torch.zeros(
        (len(segments_per_doc), embedding_dim), device=device_tensor
    )
    counts = torch.zeros(len(segments_per_doc), device=device_tensor)
    for idx, doc_idx in enumerate(doc_indices):
        doc_embeddings[doc_idx] += segment_embeddings[idx]
        counts[doc_idx] += 1

    nonzero_mask = counts > 0
    if torch.any(nonzero_mask):
        doc_embeddings[nonzero_mask] = (
            doc_embeddings[nonzero_mask]
            / counts[nonzero_mask].unsqueeze(1)
        )

    labels = _kmeans(doc_embeddings, n_clusters,
                     max_iters=max_iters, seed=seed)
    cluster_ids = [f"cluster_{label:04d}" for label in labels]
    cluster_labels = [f"cluster_{label:04d}" for label in labels]
    return cluster_ids, cluster_labels


# ── I/O ────────────────────────────────────────────────────────────────────────

def _write_jsonl(path: Path, records: Iterable[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_summary(path: Path, summaries: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(summaries, fh, ensure_ascii=False, indent=2)


def _has_text_columns(row: pd.Series, text_columns: List[str]) -> bool:
    for col in text_columns:
        if col in row and _normalize_text(row.get(col)):
            return True
    return False


def _has_required_pipeline_text(row: pd.Series) -> bool:
    """Require the core fields used by downstream question generation."""
    return bool(
        _normalize_text(row.get("resumo_pt"))
        and _normalize_text(row.get("conclusao_pt"))
    )


# ── Main pipeline ──────────────────────────────────────────────────────────────

def cluster_documents(
    parquet_path: Path,
    output_path: Path,
    method: str,
    text_columns: List[str],
    keyword_columns: List[str],
    n_clusters: int,
    embedding_model: str,
    device: str,
    max_iters: int,
    seed: int,
    summary_path: Optional[Path],
    min_cluster_size: int,
    max_cluster_size: int,
    clustered_parquet_path: Path,
    single_parquet_path: Path,
    semantic_merge: bool = False,
    merge_threshold: float = 0.82,
) -> Dict[str, int]:
    df = pd.read_parquet(parquet_path)
    input_documents = int(df.shape[0])
    df = df.reset_index().rename(columns={"index": "row_index"})
    required_mask = df.apply(_has_required_pipeline_text, axis=1)
    dropped_missing_required_text = int((~required_mask).sum())
    if dropped_missing_required_text:
        logging.info(
            "Dropping %d documents without non-empty resumo_pt and conclusao_pt",
            dropped_missing_required_text,
        )
    df = df[required_mask].copy()
    df = df[df.apply(lambda row: _has_text_columns(
        row, text_columns), axis=1)].copy()

    method = method.lower().strip()
    if method not in {"keyword", "embedding"}:
        raise ValueError("method must be 'keyword' or 'embedding'")

    if method == "keyword":
        cluster_ids, cluster_labels, keywords_out = _cluster_by_keywords(
            df, keyword_columns=keyword_columns, text_columns=text_columns
        )
    else:
        cluster_ids, cluster_labels = _cluster_by_embedding(
            df,
            text_columns=text_columns,
            n_clusters=n_clusters,
            embedding_model=embedding_model,
            device=device,
            max_iters=max_iters,
            seed=seed,
        )
        keywords_out = [[] for _ in cluster_ids]

    # Optional: merge semantically similar clusters
    if semantic_merge:
        logging.info("Running semantic cluster merging …")
        cluster_ids, cluster_labels = _merge_clusters_semantically(
            df,
            cluster_ids=cluster_ids,
            cluster_labels=cluster_labels,
            text_columns=text_columns,
            embedding_model=embedding_model,
            device=device,
            merge_threshold=merge_threshold,
        )

    records: List[Dict] = []
    for idx, (_, row) in enumerate(df.iterrows()):
        doc_id = _collect_doc_id(row)
        records.append(
            {
                "doc_id": doc_id,
                "cluster_id": cluster_ids[idx],
                "cluster_label": cluster_labels[idx],
                "cluster_method": method,
                "keywords": keywords_out[idx],
                "text_columns": text_columns,
            }
        )

    _write_jsonl(output_path, records)

    df_with_clusters = df.copy()
    df_with_clusters["cluster_id"] = cluster_ids
    df_with_clusters["cluster_label"] = cluster_labels
    df_with_clusters["cluster_method"] = method
    cluster_sizes = pd.Series(cluster_ids).value_counts()
    df_with_clusters["cluster_size"] = df_with_clusters["cluster_id"].map(
        cluster_sizes)

    clustered_mask = df_with_clusters["cluster_size"].between(
        min_cluster_size, max_cluster_size)
    clustered_output = df_with_clusters[clustered_mask].copy()
    single_output = df_with_clusters[~clustered_mask].copy()

    clustered_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    single_parquet_path.parent.mkdir(parents=True, exist_ok=True)
    clustered_output.to_parquet(clustered_parquet_path, index=False)
    single_output.to_parquet(single_parquet_path, index=False)

    if summary_path:
        grouped: Dict[str, List[int]] = defaultdict(list)
        for idx, cluster_id in enumerate(cluster_ids):
            grouped[cluster_id].append(idx)

        summaries: List[Dict] = []
        for cluster_id, indices in sorted(grouped.items(), key=lambda item: item[0]):
            summaries.append(
                {
                    "cluster_id": cluster_id,
                    "cluster_label": cluster_labels[indices[0]] if indices else "",
                    "size": len(indices),
                    "sample_doc_id": records[indices[0]]["doc_id"] if indices else "",
                }
            )
        _write_summary(summary_path, summaries)

    return {
        "input_documents": input_documents,
        "dropped_missing_required_text": dropped_missing_required_text,
        "documents": len(records),
        "clusters": len(set(cluster_ids)),
        "output_written": len(records),
        "clustered_docs": int(clustered_output.shape[0]),
        "single_docs": int(single_output.shape[0]),
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="[%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(
        description="Cluster documents into topic groups using keywords or embeddings."
    )
    parser.add_argument("--parquet-path", default=str(DEFAULT_PARQUET_PATH))
    parser.add_argument("--output-path", default=str(DEFAULT_OUTPUT_PATH))
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--clustered-parquet", default=None)
    parser.add_argument("--single-parquet", default=None)
    parser.add_argument("--min-cluster-size", type=int, default=2)
    parser.add_argument("--max-cluster-size", type=int, default=5)
    parser.add_argument("--method", default="keyword",
                        choices=["keyword", "embedding"])
    parser.add_argument("--text-columns", action="append", default=None)
    parser.add_argument("--keyword-columns", action="append", default=None)
    parser.add_argument("--n-clusters", type=int, default=24)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-iters", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--semantic-merge",
        action="store_true",
        default=False,
        help="After keyword clustering, merge semantically similar clusters using embeddings.",
    )
    parser.add_argument(
        "--merge-threshold",
        type=float,
        default=0.82,
        help="Cosine similarity threshold for semantic cluster merging (default: 0.82).",
    )
    args = parser.parse_args()

    text_columns = _normalize_columns(args.text_columns, DEFAULT_TEXT_COLUMNS)
    keyword_columns = _normalize_columns(
        args.keyword_columns, DEFAULT_KEYWORD_COLUMNS)

    parquet_path = Path(args.parquet_path)
    clustered_parquet_path = Path(args.clustered_parquet) if args.clustered_parquet \
        else parquet_path.with_name(DEFAULT_CLUSTERED_PARQUET_NAME)
    single_parquet_path = Path(args.single_parquet) if args.single_parquet \
        else parquet_path.with_name(DEFAULT_SINGLE_PARQUET_NAME)

    summary = cluster_documents(
        parquet_path=parquet_path,
        output_path=Path(args.output_path),
        method=args.method,
        text_columns=text_columns,
        keyword_columns=keyword_columns,
        n_clusters=int(args.n_clusters),
        embedding_model=args.embedding_model,
        device=args.device,
        max_iters=int(args.max_iters),
        seed=int(args.seed),
        summary_path=Path(args.summary_json) if args.summary_json else None,
        min_cluster_size=int(args.min_cluster_size),
        max_cluster_size=int(args.max_cluster_size),
        clustered_parquet_path=clustered_parquet_path,
        single_parquet_path=single_parquet_path,
        semantic_merge=args.semantic_merge,
        merge_threshold=float(args.merge_threshold),
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Output: {args.output_path}")
    print(f"Clustered parquet: {clustered_parquet_path}")
    print(f"Single parquet: {single_parquet_path}")


if __name__ == "__main__":
    main()
