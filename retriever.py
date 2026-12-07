from __future__ import annotations

import re
from typing import Any

from google import genai
from google.genai import types
from qdrant_client import QdrantClient, models

from config import (
    COLLECTION_NAME,
    DEFAULT_TOP_K,
    EMBEDDING_MODEL,
    QDRANT_API_KEY,
    QDRANT_URL,
)

ROMAN_NUMERALS = [
    "I", "II", "III", "IV", "V", "VI", "VII",
    "VIII", "IX", "X", "XI", "XII", "XIII",
]
ARABIC_TO_ROMAN = {str(i + 1): r for i, r in enumerate(ROMAN_NUMERALS)}
ROMAN_ORDER = {r: i + 1 for i, r in enumerate(ROMAN_NUMERALS)}

RE_EXPLICIT_DIEU = re.compile(r"\bđiều\s+(\d+)\b", re.IGNORECASE)
RE_EXPLICIT_CHUONG = re.compile(r"\bchương\s+([IVXLCDM]+|\d+)\b", re.IGNORECASE)


def normalize_chuong(value: str | None) -> str | None:
    """Normalize chapter references like 'chương 6' or 'vi' to 'Chương VI'."""
    if not value:
        return None
    raw = value.strip()
    m = RE_EXPLICIT_CHUONG.search(raw)
    token = m.group(1).upper() if m else raw.upper()
    if token in ARABIC_TO_ROMAN:
        return f"Chương {ARABIC_TO_ROMAN[token]}"
    if token in ROMAN_ORDER:
        return f"Chương {token}"
    return raw


def extract_query_intent(query: str) -> dict[str, Any]:
    """Detect explicit Điều numbers and Chương mentions in a user query."""
    dieu_numbers: list[int] = []
    seen_dieu: set[int] = set()
    for m in RE_EXPLICIT_DIEU.finditer(query):
        num = int(m.group(1))
        if 1 <= num <= 112 and num not in seen_dieu:
            seen_dieu.add(num)
            dieu_numbers.append(num)

    chuong: str | None = None
    m_ch = RE_EXPLICIT_CHUONG.search(query)
    if m_ch:
        normalized = normalize_chuong(m_ch.group(0))
        if normalized and normalized.replace("Chương ", "") in ROMAN_ORDER:
            chuong = normalized

    return {"dieu_numbers": dieu_numbers, "chuong": chuong}


def _point_to_chunk_dict(point: Any, score: float | None = None) -> dict[str, Any]:
    payload = point.payload or {}
    return {
        "point_id": str(point.id),
        "score": float(score if score is not None else getattr(point, "score", 0.0)),
        "chunk_key": payload.get("chunk_key", ""),
        "chunk_index": payload.get("chunk_index", 0),
        "chunk_level": payload.get("chunk_level", ""),
        "chuong_so": payload.get("chuong_so", ""),
        "chuong_ten": payload.get("chuong_ten", ""),
        "muc_so": payload.get("muc_so", ""),
        "muc_ten": payload.get("muc_ten", ""),
        "dieu_so": payload.get("dieu_so", 0),
        "dieu_tieu_de": payload.get("dieu_tieu_de", ""),
        "khoan_list": payload.get("khoan_list", []),
        "diem_list": payload.get("diem_list", []),
        "references": payload.get("references", []),
        "raw_text": payload.get("raw_text", ""),
        "text": payload.get("text", ""),
    }


def _build_qdrant_filter(
    dieu_filter: int | None = None,
    chuong_filter: str | None = None,
) -> models.Filter | None:
    conditions: list[models.FieldCondition] = []
    if dieu_filter is not None:
        conditions.append(
            models.FieldCondition(key="dieu_so", match=models.MatchValue(value=dieu_filter))
        )
    if chuong_filter:
        conditions.append(
            models.FieldCondition(
                key="chuong_so", match=models.MatchValue(value=chuong_filter)
            )
        )
    return models.Filter(must=conditions) if conditions else None


class LegalRetriever:
    """Hybrid legal retriever over the Qdrant collection luat_dat_dai_2026."""

    def __init__(
        self,
        api_key: str,
        qdrant_url: str = QDRANT_URL,
        qdrant_api_key: str | None = QDRANT_API_KEY,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ) -> None:
        self.qdrant = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
        self.genai_client = genai.Client(api_key=api_key)
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self._catalog_cache: dict[str, Any] | None = None

    def health(self) -> dict[str, Any]:
        info = self.qdrant.get_collection(self.collection_name)
        return {
            "status": "ok",
            "qdrant_url": self.qdrant_url,
            "collection": self.collection_name,
            "points_count": info.points_count,
            "vector_dim": info.config.params.vectors.size,
        }

    def _scroll_all_points(self) -> list[Any]:
        all_points: list[Any] = []
        offset = None
        while True:
            batch, next_offset = self.qdrant.scroll(
                collection_name=self.collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            all_points.extend(batch)
            if next_offset is None:
                break
            offset = next_offset
        return all_points

    def get_catalog(self) -> dict[str, Any]:
        if self._catalog_cache is not None:
            return self._catalog_cache

        points = self._scroll_all_points()
        chapters_map: dict[str, dict[str, Any]] = {}
        articles_map: dict[int, dict[str, Any]] = {}

        for pt in points:
            p = pt.payload or {}
            chuong_so = p.get("chuong_so", "")
            chuong_ten = p.get("chuong_ten", "")
            dieu_so = int(p.get("dieu_so", 0) or 0)
            dieu_tieu_de = p.get("dieu_tieu_de", "")
            muc_so = p.get("muc_so", "")

            if chuong_so:
                if chuong_so not in chapters_map:
                    chapters_map[chuong_so] = {
                        "chuong_so": chuong_so,
                        "chuong_ten": chuong_ten,
                        "_dieus": set(),
                    }
                if dieu_so > 0:
                    chapters_map[chuong_so]["_dieus"].add(dieu_so)

            if dieu_so > 0:
                if dieu_so not in articles_map:
                    articles_map[dieu_so] = {
                        "dieu_so": dieu_so,
                        "dieu_tieu_de": dieu_tieu_de,
                        "chuong_so": chuong_so,
                        "muc_so": muc_so,
                        "chunk_count": 0,
                    }
                articles_map[dieu_so]["chunk_count"] += 1

        chapters = []
        for ch in sorted(
            chapters_map.values(),
            key=lambda x: ROMAN_ORDER.get(x["chuong_so"].replace("Chương ", ""), 999),
        ):
            chapters.append(
                {
                    "chuong_so": ch["chuong_so"],
                    "chuong_ten": ch["chuong_ten"],
                    "dieu_count": len(ch["_dieus"]),
                }
            )

        articles = [articles_map[k] for k in sorted(articles_map.keys())]
        self._catalog_cache = {
            "total_chunks": len(points),
            "chapters": chapters,
            "articles": articles,
        }
        return self._catalog_cache

    def get_article(self, dieu_so: int) -> dict[str, Any] | None:
        points, _ = self.qdrant.scroll(
            collection_name=self.collection_name,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="dieu_so", match=models.MatchValue(value=dieu_so)
                    )
                ]
            ),
            limit=64,
            with_payload=True,
            with_vectors=False,
        )
        if not points:
            return None

        chunks = sorted(
            [_point_to_chunk_dict(pt, score=1.0) for pt in points],
            key=lambda c: c["chunk_index"],
        )
        first = chunks[0]
        title = first["dieu_tieu_de"]

        # Reconstruct full article text cleanly without duplicating repeated headers/lead-ins.
        seen_lines: set[str] = set()
        merged_lines: list[str] = [title]
        seen_lines.add(title)

        for idx, ch in enumerate(chunks):
            lines = ch["raw_text"].splitlines()
            for li, line in enumerate(lines):
                stripped = line.strip()
                if not stripped:
                    continue
                # Deduplicate repeated article title and shared intro/lead lines across splits.
                if li == 0 and stripped == title:
                    continue
                if idx > 0 and stripped in seen_lines and (
                    li <= 2 or re.match(r"^\d+\.\s+", stripped)
                ):
                    continue
                merged_lines.append(line)
                seen_lines.add(stripped)

        return {
            "dieu_so": dieu_so,
            "dieu_tieu_de": title,
            "chuong_so": first["chuong_so"],
            "chuong_ten": first["chuong_ten"],
            "muc_so": first["muc_so"],
            "muc_ten": first["muc_ten"],
            "chunk_count": len(chunks),
            "full_text": "\n".join(merged_lines),
            "chunks": chunks,
        }

    def embed_query(self, query: str) -> list[float]:
        resp = self.genai_client.models.embed_content(
            model=self.embedding_model,
            contents=[query],
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return list(resp.embeddings[0].values)

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        dieu_filter: int | None = None,
        chuong_filter: str | None = None,
    ) -> dict[str, Any]:
        norm_chuong = normalize_chuong(chuong_filter)
        intent = extract_query_intent(query)
        query_vec = self.embed_query(query)

        explicit_filter = _build_qdrant_filter(
            dieu_filter=dieu_filter, chuong_filter=norm_chuong
        )
        semantic_res = self.qdrant.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=explicit_filter,
            limit=top_k,
            with_payload=True,
        )
        semantic_chunks = [_point_to_chunk_dict(pt) for pt in semantic_res.points]

        merged: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        def add_chunk(ch: dict[str, Any]) -> None:
            pid = ch["point_id"]
            if pid not in seen_ids:
                seen_ids.add(pid)
                merged.append(ch)

        # Auto-include chunks for explicitly mentioned articles (when user didn't lock dieu_filter).
        if dieu_filter is None and 1 <= len(intent["dieu_numbers"]) <= 3:
            explicit_set = set(intent["dieu_numbers"])
            # Prioritize semantic hits belonging to the explicitly mentioned articles first.
            for ch in semantic_chunks:
                if ch.get("dieu_so") in explicit_set:
                    add_chunk(ch)

            per_dieu_cap = 10 if len(intent["dieu_numbers"]) == 1 else 4
            for d_num in intent["dieu_numbers"]:
                f_dieu = _build_qdrant_filter(
                    dieu_filter=d_num, chuong_filter=norm_chuong
                )
                pts, _ = self.qdrant.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=f_dieu,
                    limit=16,
                    with_payload=True,
                    with_vectors=False,
                )
                ordered = sorted(
                    [_point_to_chunk_dict(pt, score=1.0) for pt in pts],
                    key=lambda c: c["chunk_index"],
                )
                for ch in ordered[:per_dieu_cap]:
                    add_chunk(ch)

        # Auto-boost chunks from an explicitly mentioned Chương if no manual chuong_filter is set.
        if norm_chuong is None and intent["chuong"]:
            f_ch = _build_qdrant_filter(
                dieu_filter=dieu_filter, chuong_filter=intent["chuong"]
            )
            ch_res = self.qdrant.query_points(
                collection_name=self.collection_name,
                query=query_vec,
                query_filter=f_ch,
                limit=4,
                with_payload=True,
            )
            for pt in ch_res.points:
                add_chunk(_point_to_chunk_dict(pt))

        for ch in semantic_chunks:
            add_chunk(ch)

        base_limit = max(top_k, 10 if len(intent["dieu_numbers"]) == 1 else 6)
        primary_chunks = merged[:base_limit]

        # Auto-expand cross-referenced Điều numbers from top retrieved chunks when no dieu_filter is set.
        crossref_dieus: list[int] = []
        present_dieus = {int(c.get("dieu_so", 0) or 0) for c in primary_chunks}
        if dieu_filter is None:
            for ch in primary_chunks[:3]:
                for ref_str in ch.get("references") or []:
                    for m in RE_EXPLICIT_DIEU.finditer(str(ref_str)):
                        ref_num = int(m.group(1))
                        if (
                            1 <= ref_num <= 112
                            and ref_num not in present_dieus
                            and ref_num not in crossref_dieus
                        ):
                            crossref_dieus.append(ref_num)
                            if len(crossref_dieus) >= 2:
                                break
                    if len(crossref_dieus) >= 2:
                        break
                if len(crossref_dieus) >= 2:
                    break

            for ref_dieu in crossref_dieus:
                f_ref = _build_qdrant_filter(
                    dieu_filter=ref_dieu, chuong_filter=norm_chuong
                )
                pts, _ = self.qdrant.scroll(
                    collection_name=self.collection_name,
                    scroll_filter=f_ref,
                    limit=4,
                    with_payload=True,
                    with_vectors=False,
                )
                ordered_ref = sorted(
                    [_point_to_chunk_dict(pt, score=0.75) for pt in pts],
                    key=lambda c: c["chunk_index"],
                )
                for ch in ordered_ref[:1]:
                    add_chunk(ch)

        final_limit = base_limit + len(crossref_dieus)
        return {
            "chunks": merged[:final_limit],
            "detected_intent": intent,
            "applied_filters": {
                "dieu": dieu_filter,
                "chuong": norm_chuong,
            },
        }
