from __future__ import annotations

import time
from collections.abc import Generator
from typing import Any

from google import genai
from google.genai import types

from config import (
    DEFAULT_TOP_K,
    LLM_FALLBACK_MODEL,
    LLM_MODEL,
    MAX_HISTORY_TURNS,
)
from retriever import LegalRetriever

LEGAL_SYSTEM_PROMPT = """Bạn là Trợ lý Pháp lý AI chuyên tra cứu **Dự thảo Luật Đất đai sửa đổi năm 2026** (gồm 13 Chương, 112 Điều).

NGUYÊN TẮC BẮT BUỘC:
1. CHỈ trả lời dựa trên nội dung trong phần `NGỮ CẢNH PHÁP LÝ` được cung cấp bên dưới. Tuyệt đối KHÔNG bịa đặt điều luật, thời hạn, mức phạt, số liệu hoặc thủ tục không có trong ngữ cảnh.
2. Khi trả lời, LUÔN trích dẫn rõ căn cứ theo định dạng `[Điều X]` hoặc `[Điều X, Khoản Y]` (hoặc `[Điều X, Khoản Y, Điểm z]`).
3. Nếu ngữ cảnh được cung cấp không đề cập hoặc không đủ thông tin để kết luận (ví dụ câu hỏi ngoài phạm vi Luật Đất đai như giao thông, hình sự, thuế thu nhập cá nhân..., hoặc hỏi Điều luật vượt quá 112 Điều), hãy nói rõ Dự thảo Luật Đất đai sửa đổi năm 2026 (gồm 13 Chương, 112 Điều) không quy định hoặc không có Điều luật đó.
4. Trình bày bằng tiếng Việt rõ ràng, mạch lạc theo cấu trúc Markdown (tóm tắt ngắn gọn trước, sau đó liệt kê gạch đầu dòng theo từng Điều/Khoản và in đậm các mốc ngày tháng, con số, điều kiện quan trọng)."""


def format_legal_context(chunks: list[dict[str, Any]]) -> str:
    if not chunks:
        return "(Không tìm thấy đoạn văn bản pháp lý nào phù hợp.)"

    blocks: list[str] = []
    for idx, ch in enumerate(chunks, 1):
        loc_parts = [ch.get("chuong_so", "")]
        if ch.get("muc_so"):
            loc_parts.append(ch["muc_so"])
        loc_parts.append(ch.get("dieu_tieu_de", ""))
        loc = " > ".join(p for p in loc_parts if p)

        khoan_str = ",".join(str(k) for k in ch.get("khoan_list") or []) or "toàn điều"
        diem_str = ",".join(ch.get("diem_list") or [])
        detail = f"Khoản: [{khoan_str}]" + (f" | Điểm: [{diem_str}]" if diem_str else "")

        blocks.append(
            f"--- TRÍCH ĐOẠN #{idx} (score={ch.get('score', 0.0):.4f}) ---\n"
            f"Vị trí: {loc}\n"
            f"Phạm vi: {detail}\n"
            f"Nội dung:\n{ch.get('raw_text', '')}"
        )
    return "\n\n".join(blocks)


def serialize_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for ch in chunks:
        raw = ch.get("raw_text", "")
        snippet = raw.replace("\n", " ").strip()
        if len(snippet) > 260:
            snippet = snippet[:257] + "..."
        sources.append(
            {
                "point_id": ch.get("point_id", ""),
                "score": round(float(ch.get("score", 0.0)), 4),
                "dieu_so": ch.get("dieu_so", 0),
                "dieu_tieu_de": ch.get("dieu_tieu_de", ""),
                "chuong_so": ch.get("chuong_so", ""),
                "chuong_ten": ch.get("chuong_ten", ""),
                "muc_so": ch.get("muc_so", ""),
                "khoan_list": ch.get("khoan_list", []),
                "diem_list": ch.get("diem_list", []),
                "chunk_level": ch.get("chunk_level", ""),
                "snippet": snippet,
            }
        )
    return sources


def _is_retryable_or_quota_error(exc: Exception) -> bool:
    msg = str(exc)
    return any(
        code in msg
        for code in (
            "429",
            "RESOURCE_EXHAUSTED",
            "404",
            "NOT_FOUND",
            "503",
            "504",
            "UNAVAILABLE",
            "DEADLINE_EXCEEDED",
            "Timeout",
            "timed out",
        )
    )


class LegalRAGEngine:
    """Conversational RAG engine over Qdrant + Gemini for Vietnamese Land Law 2026."""

    def __init__(
        self,
        api_key: str,
        retriever: LegalRetriever | None = None,
        llm_model: str = LLM_MODEL,
        fallback_model: str = LLM_FALLBACK_MODEL,
    ) -> None:
        self.api_key = api_key
        self.retriever = retriever or LegalRetriever(api_key=api_key)
        self.genai_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version="v1beta", timeout=25_000),
        )
        self.llm_model = llm_model
        self.fallback_model = fallback_model
        self.sessions: dict[str, list[dict[str, str]]] = {}

    def clear_session(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def _get_history(self, session_id: str) -> list[dict[str, str]]:
        return self.sessions.setdefault(session_id, [])

    def _append_history(self, session_id: str, query: str, answer: str) -> None:
        hist = self._get_history(session_id)
        hist.append({"role": "user", "content": query})
        hist.append({"role": "model", "content": answer})
        max_msgs = MAX_HISTORY_TURNS * 2
        if len(hist) > max_msgs:
            del hist[: len(hist) - max_msgs]

    def contextualize_query(self, query: str, history: list[dict[str, str]]) -> str:
        """Rewrite follow-up queries using recent conversation turns so retrieval stays accurate."""
        if not history:
            return query

        recent = history[-4:]
        hist_lines = [
            f"{'Người dùng' if m['role'] == 'user' else 'Trợ lý'}: {m['content'][:500]}"
            for m in recent
        ]
        prompt = (
            "Dựa vào lịch sử hội thoại sau, hãy viết lại câu hỏi mới nhất của người dùng "
            "thành một câu hỏi tìm kiếm pháp lý độc lập, rõ nghĩa bằng tiếng Việt "
            "(giữ nguyên hoặc bổ sung rõ số Điều, Khoản, Chương nếu câu hỏi đang dùng đại từ "
            "như 'điều này', 'khoản trên', 'vấn đề đó'). Chỉ trả về duy nhất câu hỏi đã viết lại, "
            "không giải thích thêm.\n\n"
            "Lịch sử:\n"
            + "\n".join(hist_lines)
            + f"\n\nCâu hỏi mới nhất: {query}"
        )

        for model_name in (self.fallback_model, self.llm_model):
            try:
                resp = self.genai_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        max_output_tokens=512,
                    ),
                )
                rewritten = (resp.text or "").strip()
                if rewritten:
                    return rewritten
            except Exception:
                continue
        return query

    def _build_contents(
        self,
        history: list[dict[str, str]],
        query: str,
        context_text: str,
    ) -> list[types.Content]:
        contents: list[types.Content] = []
        for msg in history[-(MAX_HISTORY_TURNS * 2) :]:
            role = "model" if msg["role"] in ("model", "assistant") else "user"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=msg["content"])],
                )
            )

        user_prompt = (
            f"NGỮ CẢNH PHÁP LÝ (trích từ Dự thảo Luật Đất đai sửa đổi năm 2026):\n"
            f"{context_text}\n\n"
            f"CÂU HỎI CỦA NGƯỜI DÙNG:\n{query}"
        )
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_prompt)],
            )
        )
        return contents

    def _candidate_models(self) -> list[str]:
        candidates: list[str] = []
        for m in (
            self.llm_model,
            self.fallback_model,
            "gemini-3.5-flash",
            "gemini-3.5-flash-lite",
        ):
            if m and m not in candidates:
                candidates.append(m)
        return candidates

    def chat(
        self,
        session_id: str,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        dieu_filter: int | None = None,
        chuong_filter: str | None = None,
    ) -> dict[str, Any]:
        history = self._get_history(session_id)
        standalone_query = self.contextualize_query(query, history)
        retrieval = self.retriever.retrieve(
            standalone_query,
            top_k=top_k,
            dieu_filter=dieu_filter,
            chuong_filter=chuong_filter,
        )
        chunks = retrieval["chunks"]
        sources = serialize_sources(chunks)
        context_text = format_legal_context(chunks)
        contents = self._build_contents(history, query, context_text)

        last_exc: Exception | None = None
        used_model = self.llm_model
        answer_text = ""

        for model_name in self._candidate_models():
            for attempt in range(2):
                try:
                    resp = self.genai_client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=LEGAL_SYSTEM_PROMPT,
                            temperature=0.2,
                        ),
                    )
                    answer_text = (resp.text or "").strip()
                    used_model = model_name
                    break
                except Exception as exc:
                    last_exc = exc
                    if _is_retryable_or_quota_error(exc):
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    raise
            if answer_text:
                break

        if not answer_text:
            raise RuntimeError(f"Gemini generation failed: {last_exc}")

        self._append_history(session_id, query, answer_text)
        return {
            "session_id": session_id,
            "query": query,
            "standalone_query": standalone_query,
            "answer": answer_text,
            "model": used_model,
            "sources": sources,
            "detected_intent": retrieval["detected_intent"],
            "applied_filters": retrieval["applied_filters"],
        }

    def chat_stream(
        self,
        session_id: str,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        dieu_filter: int | None = None,
        chuong_filter: str | None = None,
    ) -> Generator[dict[str, Any], None, None]:
        history = self._get_history(session_id)
        standalone_query = self.contextualize_query(query, history)
        retrieval = self.retriever.retrieve(
            standalone_query,
            top_k=top_k,
            dieu_filter=dieu_filter,
            chuong_filter=chuong_filter,
        )
        chunks = retrieval["chunks"]
        sources = serialize_sources(chunks)
        context_text = format_legal_context(chunks)
        contents = self._build_contents(history, query, context_text)

        yield {
            "type": "meta",
            "session_id": session_id,
            "standalone_query": standalone_query,
            "sources": sources,
            "detected_intent": retrieval["detected_intent"],
            "applied_filters": retrieval["applied_filters"],
            "model": self.llm_model,
        }

        emitted_parts: list[str] = []
        used_model = self.llm_model
        last_exc: Exception | None = None
        completed = False

        for model_name in self._candidate_models():
            for attempt in range(2):
                emitted_any = False
                try:
                    stream = self.genai_client.models.generate_content_stream(
                        model=model_name,
                        contents=contents,
                        config=types.GenerateContentConfig(
                            system_instruction=LEGAL_SYSTEM_PROMPT,
                            temperature=0.2,
                        ),
                    )
                    used_model = model_name
                    for chunk in stream:
                        txt = getattr(chunk, "text", None)
                        if txt:
                            emitted_any = True
                            emitted_parts.append(txt)
                            yield {"type": "token", "text": txt}
                    completed = True
                    break
                except Exception as exc:
                    last_exc = exc
                    if not emitted_any and _is_retryable_or_quota_error(exc):
                        time.sleep(1.5 * (attempt + 1))
                        continue
                    yield {"type": "error", "message": str(exc)}
                    return
            if completed:
                break

        if not completed:
            yield {"type": "error", "message": f"Gemini generation failed: {last_exc}"}
            return

        full_answer = "".join(emitted_parts).strip()
        if full_answer:
            self._append_history(session_id, query, full_answer)
        yield {"type": "done", "answer": full_answer, "model": used_model}
