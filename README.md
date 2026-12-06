# Chatbot Tra cứu Dự thảo Luật Đất đai sửa đổi năm 2026

Chatbot RAG tiếng Việt truy xuất trực tiếp từ collection `luat_dat_dai_2026` (**180 chunks**, **13 Chương**, **112 Điều**, vector `gemini-embedding-001` dim=3072) trên **Qdrant** (`http://localhost:6333`) và sinh câu trả lời có trích dẫn căn cứ bằng **Gemini** (`gemini-2.5-flash`).

## 1. Cấu trúc thư mục
- `config.py` — Cấu hình Qdrant, model Gemini và nạp `GEMINI_API_KEY`.
- `retriever.py` — Truy xuất lai (Hybrid): tìm kiếm ngữ nghĩa trên Qdrant + tự động nhận diện `Điều X` / `Chương Y` + tra cứu mục lục và toàn văn Điều.
- `rag_engine.py` — Viết lại câu hỏi nối tiếp đa lượt, prompt bám sát điều luật chống bịa đặt, streaming với fallback `gemini-3.5-flash-lite`.
- `app.py` — FastAPI server (`/api/health`, `/api/catalog`, `/api/articles/{dieu_so}`, `/api/search`, `/api/chat`, `/api/chat/stream`, `DELETE /api/sessions/{id}`).
- `static/` — Giao diện Web chat streaming (hiển thị thẻ nguồn căn cứ, bộ lọc Chương/Điều, modal xem toàn văn Điều).
- `cli_chat.py` — Giao diện trò chuyện trực tiếp trên terminal.
- `test_chatbot.py` — Bộ 7 ca kiểm thử tự động API, đa lượt, chống bịa đặt và SSE streaming.

## 2. Khởi chạy

### Bước 1: Đảm bảo Qdrant đang chạy ở cổng `6333`
Nếu chưa chạy, khởi động từ thư mục `buoi-3-rag`:
```powershell
& "f:\AI Harness Engneering\buoi-3-rag\start-qdrant.ps1"
```

### Bước 2: Chạy Web Chatbot
```powershell
python "f:\AI Harness Engneering\Buoi-4\chatbot\app.py" --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại: `http://127.0.0.1:8000`

### Hoặc chạy Terminal CLI Chat
```powershell
python "f:\AI Harness Engneering\Buoi-4\chatbot\cli_chat.py"
```

## 3. Chạy kiểm thử tự động
```powershell
python -m unittest "f:\AI Harness Engneering\Buoi-4\chatbot\test_chatbot.py" -v
```
