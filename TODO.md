# CS Study Copilot — Project Progress & TODO

> **Mục tiêu:** Trợ lý học tập **100% Local & Offline** cho tài liệu Khoa học Máy tính, dùng `Qwen2.5-7B-Instruct` (`Q4_K_M`), PostgreSQL + `pgvector`, và LangChain + LangGraph.

---

## Môi trường & Thông số đã chốt (Local-Only)

- **LLM:** `model/Qwen2.5-7B-Instruct-Q4_K_M.gguf` chạy qua `llama-cpp-python` (`ChatLlamaCpp`)
  - `n_ctx=4096`, `n_threads=4`, `temperature=0.1`
  - **Benchmark thực tế:** `3.04 tokens/s` | RAM tiến trình: `~6.3 GB` (loaded) → `~7.5 GB` (generating)
- **Database:** PostgreSQL 16.16 + `pgvector 1.0.0` chạy trong Docker container `cs-study-postgres` (port `5432`, volume `cs-study-postgres-data`, DB `cs_study_copilot`)
- **Embedding & OCR (sẽ dùng ở Phase 2):** `intfloat/multilingual-e5-small` (384 dims, max 512 tokens) + `PaddleOCR`

---

## Phase 1: Nền tảng Core, Database & LLM Runtime — [DONE]

- [x] **Cấu trúc thư mục & Dependencies:**
  - `requirements.txt`, `.env.example`, `.env`
  - Khung thư mục: `app/core/`, `app/database/` (`models/`, `repositories/`, `migrations/`), `app/llm/`, `app/ingestion/`, `app/retrieval/`, `app/nodes/`, `scripts/`
- [x] **Core Config & Database Connection:**
  - `app/core/config.py`: `Settings` + `get_settings()` (đọc `.env`, cấu hình `llama.cpp` và `PostgreSQL`)
  - `app/database/connection.py`: `engine` (SQLAlchemy + `psycopg3`) + `verify_postgres_and_pgvector()`
  - `app/database/session.py`: `Base`, `SessionLocal`, `get_db_session()` (tự động commit/rollback)
- [x] **LLM Runtime & Structured Output:**
  - `app/llm/model.py`: `get_llm()` trả về instance `ChatLlamaCpp` cached
  - `app/llm/prompts.py`: Prompt tối giản cho `Router`, `Grader`, `Rewrite`, `Graph Extractor`, `Generator`, `Summarizer`, `Quiz`, `OCR Description`
  - `app/llm/structured_output.py`: `invoke_structured()` bọc `with_structured_output()` kèm retry và JSON-extraction fallback
- [x] **Kiểm thử & Benchmark:**
  - `scripts/benchmark_llm.py`: Đo `tokens/s` và RAM của `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (**PASSED**: `3.04 tokens/s`)
  - `scripts/test_phase1.py`: Kiểm tra PostgreSQL + `pgvector` + Qwen structured output (**PASSED**)
- [x] **Database Models, Alembic & Repositories (Đã chuẩn hóa ràng buộc & HNSW):**
  - `app/database/models/document.py`: `Course`, `Document` (`uq_document_course_hash`), `DocumentPage` (`uq_document_page_number`), `Chunk` (`uq_chunk_doc_idx`, `ck_chunk_content_type`, HNSW index `ix_chunks_embedding_hnsw`, `parent_chunk_id`, `section_path`, `content_type`, `token_count`), `IngestionMetadata` (`ck_ingestion_status`, `error_message`)
  - `app/database/models/graph.py`: `GraphNode` (`uq_graph_node_type_name`), `GraphEdge` (`uq_graph_edge_source`, `ck_edge_confidence_range`, relationships `source_node`/`target_node`)
  - `app/database/models/conversation.py`: `Conversation` (`thread_id` liên kết LangGraph Checkpointer), `Message` (`ck_message_role`)
  - `app/database/migrations/`: `07062b723688_initial_schema.py` (đã thêm `CREATE EXTENSION IF NOT EXISTS vector;`) + migration tiếp theo cho constraints/HNSW/chunking fields
  - `app/database/repositories/`: `course_repo.py`, `document_repo.py` (`error_message`), `chunk_repo.py` (`create_chunk`, `get_parent_chunk`, `search_similar` lọc `content_types`/`page_number`), `graph_repo.py` (`get_edges_for_document` eager load)
  - `scripts/test_db_schema.py`: Kiểm thử toàn bộ `IntegrityError` constraints, `ix_chunks_embedding_hnsw`, `parent_chunk_id` và `pgvector` search

---

## Phase 2: Hybrid Local Ingestion & Chunking Nâng Cao — [TODO]

- [ ] **Manifest & Hashing:** `hash_store.py`, `manifest.py` (SHA-256 + version pipeline check để skip nếu không đổi)
- [ ] **Parsers & Vision/OCR:** `parser.py` (`PyMuPDF4LLM`, `python-docx`, `python-pptx`), `vision_processor.py`, `ocr_processor.py` (Image Filter → `PaddleOCR` cache theo hash ảnh → `Qwen2.5-7B` mô tả text → lưu ảnh gốc + metadata)
- [ ] **Chunking Nâng Cao (`app/ingestion/chunker.py`) — Đặc tả bắt buộc:**
  - Heading-Aware Splitting (`#`, `##`, `###`) → lưu `section_path` + Contextual Header Injection `[Môn: {course} | Mục: {section_path}]` khi embed
  - Sliding Window Overlap: `chunk_size` ~350–450 tokens (≤ 512 token của `multilingual-e5-small`), `overlap` = 60–80 tokens (~15–20%), ưu tiên ranh giới `\n\n` → `\n` → `. `
  - Atomic Blocks: giữ nguyên `code`, `table`, `diagram_ocr`; nếu bảng > 450 tokens phải lặp lại header bảng ở đầu chunk tiếp theo
  - Hỗ trợ Parent-Child (`parent_chunk_id`)
  - E5 Prefix Convention: `"passage: "` cho chunk, `"query: "` cho câu hỏi
- [ ] **Builders:** `vector_builder.py` (`intfloat/multilingual-e5-small` → `pgvector`), `graph_builder.py` (`graph_nodes` & `graph_edges` có `evidence`, `confidence`, `source_document_id`, `source_page`)
- [ ] **Kiểm thử Phase 2:** Script test Ingestion + Incremental Skip

---

## Phase 3: Retrieval & LangGraph Workflow — [TODO]

- [ ] `app/retrieval/`: `vector_retriever.py` (`pgvector` + HNSW), `graph_retriever.py` (PostgreSQL + `NetworkX`), `hybrid_retriever.py`
- [ ] `app/nodes/`: `router.py`, `retriever.py`, `grader.py`, `rewrite.py` (`retry_count <= 2`), `generator.py` (bắt buộc citation `[file_name, page/slide]`)
- [ ] LangGraph workflow + **PostgreSQL Checkpointer** (`langgraph-checkpoint-postgres`, đồng bộ `Conversation.thread_id`)
- [ ] Script kiểm thử End-to-End Querying

---

## Lệnh hay dùng

```powershell
# Kích hoạt môi trường ảo
.venv\Scripts\Activate.ps1

# Bật PostgreSQL Docker (nếu đã tắt)
docker start cs-study-postgres

# Tạo và áp dụng Alembic migration
alembic revision --autogenerate -m "add_constraints_hnsw_and_chunking_fields"
alembic upgrade head

# Chạy kiểm thử DB schema, constraints & HNSW
python -m scripts.test_db_schema

# Chạy benchmark LLM / kiểm thử Phase 1
python -m scripts.benchmark_llm
python -m scripts.test_phase1
```
