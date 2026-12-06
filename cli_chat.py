from __future__ import annotations

import os
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import load_gemini_api_key
from rag_engine import LegalRAGEngine
from retriever import normalize_chuong


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8")

    api_key = load_gemini_api_key()
    engine = LegalRAGEngine(api_key=api_key)
    health = engine.retriever.health()
    session_id = f"cli-{uuid.uuid4().hex[:8]}"

    dieu_filter: int | None = None
    chuong_filter: str | None = None

    print("=== CHATBOT TRA CỨU DỰ THẢO LUẬT ĐẤT ĐAI 2026 (CLI) ===")
    print(f"Qdrant: {health['collection']} ({health['points_count']} chunks, dim={health['vector_dim']})")
    print("Lệnh hỗ trợ: /dieu <số>, /chuong <Chương V>, /clearfilter, /reset, /quit\n")

    while True:
        try:
            prompt_prefix = "Bạn"
            if dieu_filter or chuong_filter:
                tags = [x for x in (chuong_filter, f"Điều {dieu_filter}" if dieu_filter else None) if x]
                prompt_prefix += f" [{', '.join(tags)}]"
            query = input(f"{prompt_prefix}> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not query:
            continue
        if query in ("/quit", "/exit"):
            print("Tạm biệt!")
            break
        if query == "/reset":
            engine.clear_session(session_id)
            session_id = f"cli-{uuid.uuid4().hex[:8]}"
            print("[Đã làm mới cuộc trò chuyện]\n")
            continue
        if query == "/clearfilter":
            dieu_filter = None
            chuong_filter = None
            print("[Đã xóa bộ lọc Chương/Điều]\n")
            continue
        if query.startswith("/dieu "):
            arg = query.split(maxsplit=1)[1].strip()
            if arg.isdigit() and 1 <= int(arg) <= 112:
                dieu_filter = int(arg)
                print(f"[Đã đặt bộ lọc: Điều {dieu_filter}]\n")
            else:
                print("[Lỗi: Số Điều hợp lệ từ 1 đến 112]\n")
            continue
        if query.startswith("/chuong "):
            arg = query.split(maxsplit=1)[1].strip()
            chuong_filter = normalize_chuong(arg)
            print(f"[Đã đặt bộ lọc: {chuong_filter}]\n")
            continue

        print("\nTrợ lý> ", end="", flush=True)
        sources = []
        for ev in engine.chat_stream(
            session_id=session_id,
            query=query,
            dieu_filter=dieu_filter,
            chuong_filter=chuong_filter,
        ):
            if ev["type"] == "meta":
                sources = ev.get("sources", [])
            elif ev["type"] == "token":
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "error":
                print(f"\n[Lỗi: {ev['message']}]")
        print("\n")
        if sources:
            cites = ", ".join(
                f"Điều {s['dieu_so']}" if s["dieu_so"] > 0 else s["dieu_tieu_de"]
                for s in sources
            )
            print(f"[Căn cứ truy xuất: {cites}]\n")


if __name__ == "__main__":
    main()
