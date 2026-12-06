from __future__ import annotations

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from fastapi.testclient import TestClient

from app import app
from retriever import extract_query_intent, normalize_chuong


class TestLandLawChatbot(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_01_health_and_catalog(self) -> None:
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        health = r_health.json()
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["collection"], "luat_dat_dai_2026")
        self.assertEqual(health["points_count"], 180)
        self.assertEqual(health["vector_dim"], 3072)

        r_cat = self.client.get("/api/catalog")
        self.assertEqual(r_cat.status_code, 200)
        cat = r_cat.json()
        self.assertEqual(len(cat["chapters"]), 13)
        self.assertEqual(len(cat["articles"]), 112)

    def test_02_article_endpoint(self) -> None:
        r_ok = self.client.get("/api/articles/34")
        self.assertEqual(r_ok.status_code, 200)
        art = r_ok.json()
        self.assertEqual(art["dieu_so"], 34)
        self.assertGreater(art["chunk_count"], 1)
        self.assertIn("Thu hồi đất", art["dieu_tieu_de"])
        self.assertTrue(len(art["full_text"]) > 1000)

        r_missing = self.client.get("/api/articles/999")
        self.assertEqual(r_missing.status_code, 404)

    def test_03_intent_extraction(self) -> None:
        intent = extract_query_intent("Điều 109 hiệu lực thế nào?")
        self.assertEqual(intent["dieu_numbers"], [109])
        self.assertEqual(normalize_chuong("chương 6"), "Chương VI")
        self.assertEqual(normalize_chuong("Chương V"), "Chương V")

    def test_04_chat_effective_date(self) -> None:
        resp = self.client.post(
            "/api/chat",
            json={
                "session_id": "test-effective-date",
                "query": "Luật Đất đai sửa đổi năm 2026 có hiệu lực thi hành từ ngày nào?",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        source_dieus = [s["dieu_so"] for s in data["sources"]]
        self.assertIn(109, source_dieus)
        self.assertIn("2027", data["answer"])
        self.assertIn("109", data["answer"])

    def test_05_chat_multiturn_followup(self) -> None:
        sid = "test-multiturn-34"
        r1 = self.client.post(
            "/api/chat",
            json={"session_id": sid, "query": "Điều 34 quy định về nội dung gì?"},
        )
        self.assertEqual(r1.status_code, 200)
        self.assertIn(34, [s["dieu_so"] for s in r1.json()["sources"]])

        r2 = self.client.post(
            "/api/chat",
            json={
                "session_id": sid,
                "query": "Khoản 1 điều này nêu các loại công trình nào?",
            },
        )
        self.assertEqual(r2.status_code, 200)
        d2 = r2.json()
        standalone = d2["standalone_query"].lower()
        self.assertTrue(
            "34" in standalone or "thu hồi đất" in standalone,
            f"Expected standalone_query to resolve context, got: {d2['standalone_query']}",
        )
        self.assertIn(34, [s["dieu_so"] for s in d2["sources"]])
        ans_lower = d2["answer"].lower()
        self.assertTrue(
            "trụ sở" in ans_lower or "công trình sự nghiệp" in ans_lower,
            f"Expected answer to mention Khoản 1 Điều 34 items, got: {d2['answer']}",
        )

        r_del = self.client.delete(f"/api/sessions/{sid}")
        self.assertEqual(r_del.status_code, 200)

    def test_06_chat_out_of_scope_no_hallucination(self) -> None:
        resp = self.client.post(
            "/api/chat",
            json={
                "session_id": "test-out-of-scope",
                "query": "Mức phạt tiền lỗi vượt đèn đỏ đối với xe máy năm 2026 là bao nhiêu?",
            },
        )
        self.assertEqual(resp.status_code, 200)
        ans_lower = resp.json()["answer"].lower()
        refusal_signals = [
            "không quy định",
            "không có thông tin",
            "không đề cập",
            "ngoài phạm vi",
            "không tìm thấy",
            "không điều chỉnh",
            "không chứa",
        ]
        self.assertTrue(
            any(p in ans_lower for p in refusal_signals),
            f"Expected grounded refusal for out-of-scope question, got: {resp.json()['answer']}",
        )

    def test_07_chat_stream_sse(self) -> None:
        with self.client.stream(
            "POST",
            "/api/chat/stream",
            json={
                "session_id": "test-sse-stream",
                "query": "Giải thích khái niệm bồi thường về đất theo Điều 3",
            },
        ) as resp:
            self.assertEqual(resp.status_code, 200)
            events = []
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))

        meta_events = [e for e in events if e.get("type") == "meta"]
        token_events = [e for e in events if e.get("type") == "token"]
        done_events = [e for e in events if e.get("type") == "done"]

        self.assertEqual(len(meta_events), 1)
        self.assertIn(3, [s["dieu_so"] for s in meta_events[0]["sources"]])
        self.assertGreater(len(token_events), 0)
        combined = "".join(e["text"] for e in token_events).strip()
        self.assertTrue(len(combined) > 20)
        self.assertEqual(len(done_events), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
