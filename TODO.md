# CS Study Copilot — Project Progress & TODO

> **Mục tiêu:** Trợ lý học tập **100% Local & Offline** cho tài liệu Khoa học Máy tính, dùng `Qwen2.5-7B-Instruct` (`Q4_K_M`), PostgreSQL + `pgvector`, và LangChain + LangGraph.

---

## Môi trường & Thông số đã chốt (Local-Only)

- **LLM:** `model/Qwen2.5-7B-Instruct-Q4_K_M.gguf` chạy qua `llama-cpp-python` (`ChatLlamaCpp`)
  - `n_ctx=4096`, `n_threads=4`, `temperature=0.1`, `max_tokens=512` (structured output: `256`), ngân sách prompt RAG `2500` token
  - **Benchmark thực tế:** `3.04 tokens/s` | RAM tiến trình: `~6.3 GB` (loaded) → `~7.5 GB` (generating)
- **Database:** PostgreSQL 16.16 + `pgvector 1.0.0` chạy trong Docker container `cs-study-postgres` (port `5432`, volume `cs-study-postgres-data`, DB `cs_study_copilot`)
- **Embedding & OCR:** `intfloat/multilingual-e5-small` (384 dims, max 512 tokens) + `PaddleOCR` (`lang="vi"`)

---

## Phase 1: Nền tảng Core, Database & LLM Runtime — [DONE — 21/12/2026 00:16]

- [x] **Cấu trúc thư mục & Dependencies:** `requirements.txt`, `.env.example`, `.env`, `.gitignore` *(20/12/2026 23:18)*
- [x] **Core Config & Database Connection:** `app/core/config.py`, `app/database/connection.py`, `app/database/session.py` *(20/12/2026 23:18)*
- [x] **LLM Runtime & Structured Output:** `app/llm/model.py`, `app/llm/prompts.py`, `app/llm/structured_output.py` *(20/12/2026 23:25 — chuyển sang `llama.cpp`)*
- [x] **Database Models, Alembic & Repositories:** *(21/12/2026 00:16)*
  - `app/database/models/` (`document.py`, `graph.py`, `conversation.py`) với `uq_document_course_hash`, `uq_document_page_number`, `uq_chunk_doc_idx`, `ix_chunks_embedding_hnsw`, `parent_chunk_id`, `section_path`, `content_type`, `token_count`, `CheckConstraint`s, `Conversation.thread_id`
  - `app/database/migrations/versions/`: `07062b723688_initial_schema.py`, `98c6c5305d46_add_constraints_hnsw_and_chunking_fields.py`, `a1b2c3d4e5f6_add_check_constraints.py`
  - `app/database/repositories/`: `course_repo.py`, `document_repo.py`, `chunk_repo.py`, `graph_repo.py`
- [x] **Kiểm thử Phase 1:** `scripts/benchmark_llm.py`, `scripts/test_phase1.py`, `scripts/test_db_schema.py` *(21/12/2026 00:16)*

---

## Phase 2: Hybrid Local Ingestion & Vector RAG — [DONE — 23/12/2026 19:18]

- [x] **Cấu hình & Repositories mở rộng:** *(23/12/2026 19:14)*
  - `app/core/config.py` & `.env.example`: đường dẫn `data/raw`, `data/parsed_md`, `data/extracted_images`, `data/ocr_cache`, `ocr_lang="vi"`, `enable_ocr_llm_description=False` (bật bằng `--describe-images`), `parser_version=1.1`, `parser_version`, `chunking_version`, `chunk_size_tokens=400`, `chunk_overlap_tokens=70`
  - `document_repo.py` (`get_by_file_path`, `delete_document_contents`, `get_pages_for_document`) & `chunk_repo.py` (`search_similar_with_scores`, `get_chunks_for_document`)
- [x] **Manifest & Hashing:** `app/ingestion/hash_store.py` (`compute_file_sha256`, `compute_bytes_sha256`, `ImageCacheStore`), `app/ingestion/manifest.py` (`evaluate_ingestion_action`: `skip` / `ingest_new` / `reprocess_all` / `rebuild_vectors`) *(23/12/2026 19:15)*
- [x] **Parsers & Vision/OCR:** *(23/12/2026 19:15)*
  - `app/ingestion/parser.py`: Parse `.pdf` (`pymupdf` + `pymupdf4llm`), `.docx` (`python-docx`), `.pptx` (`python-pptx`), `.md` sang Markdown từng trang + xuất `data/parsed_md/`
  - `app/ingestion/vision_processor.py`: Lọc icon/logo nhỏ, tỷ lệ dị biệt, ảnh đơn sắc, ảnh trùng SHA-256; lưu ảnh gốc tại `data/extracted_images/`
  - `app/ingestion/ocr_processor.py`: `PaddleOCR` lazy singleton (cache theo SHA-256 ảnh) + `Qwen2.5-7B` tạo mô tả text khi bật `--describe-images`, mặc định chỉ OCR (`<!-- DIAGRAM_OCR_START -->`)
- [x] **Chunking Nâng Cao (`app/ingestion/chunker.py`):** *(23/12/2026 19:16)*
  - Chia phân cấp theo đề mục Markdown (`#` → `##` → `###` → fallback Sliding Window `400` tokens, overlap `70` tokens)
  - Giữ nguyên khối `code`, `table` (lặp lại header khi bảng quá dài), `diagram_ocr`
  - Hỗ trợ Parent-Child (`parent_chunk_id`) + Contextual Header Injection + E5 prefix (`"passage: "` / `"query: "`)
- [x] **Vector Builder, Pipeline & Retrieval:** *(23/12/2026 19:17)*
  - `app/ingestion/vector_builder.py` (`LocalEmbedder` dùng `intfloat/multilingual-e5-small` CPU)
  - `app/ingestion/pipeline.py` (`ingest_file` transaction + rollback + ghi lỗi `IngestionMetadata`)
  - `app/retrieval/vector_retriever.py` (`VectorRetriever` thuần logic + mở rộng parent chunk) & `app/retrieval/rag_qa.py` (`answer_with_vector_rag` kèm citation)
- [x] **Kiểm thử Phase 2:** *(23/12/2026 19:18 — bổ sung `tools.py` lúc 19:30)*
  - `scripts/tools.py`: CLI + Interactive menu kiểm thử Phase 1 & 2 theo file cụ thể (`check`, `ingest`, `ask`, `inspect`)
  - `scripts/test_chunker.py` (**PASSED** trên CPU)
  - `scripts/test_ingestion.py` (chạy kiểm tra ingestion + incremental skip trên PostgreSQL)
  - `scripts/test_vector_rag.py` (chạy kiểm tra pgvector HNSW + Qwen2.5-7B citation)

---

## Hardening sau audit

### Batch 1 — [Đã xong code & kiểm thử, chờ duyệt — 23/12/2026]

- [x] Model chỉ load một lần, `temperature` / `max_tokens` theo từng lời gọi
- [x] Re-ingest an toàn: xử lý nặng trước, ghi DB trong một transaction
- [x] `rebuild_vectors` dùng đúng tên môn hiển thị
- [x] `--describe-images` thay cho `--no-ocr-llm` (mặc định chỉ OCR); `parser_version=1.1`
- [x] Ngân sách token cho prompt RAG; giới hạn trả lời `512` token
- [x] Trả lời theo ngôn ngữ câu hỏi; nhãn nguồn `[file, page N]`
- [x] Gọi LLM qua `ChatPromptTemplate` + LCEL

### Batch 2 — [TODO]

- [ ] `chunker.py`: giới hạn 512 token của E5 (tính cả header và prefix) và `section_path` qua ranh giới trang (audit #4, #7)
- [ ] Embedder chạy offline thật sự (`local_files_only=True`): hiện khi load có cảnh báo gửi request tới HF Hub
- [ ] OCR tiếng Việt mất ký tự: `PP-OCRv6_medium_rec` không có `ị ế ỏ ố ả ớ` trong từ điển. Ảnh hưởng cả text lưu mặc định lẫn mô tả của Qwen (đã thấy mô tả bị đảo nghĩa)

### Batch 3 & 4 — [TODO]

- [ ] HNSW iterative scan, ngưỡng điểm tương đồng, citation DOCX theo `section_path`, adapter `langchain-core` (audit #5, #6, #8)
- [ ] Spike grammar / `response_format` sau `invoke_structured()` (audit #9)

---

## Phase 3: Knowledge Graph & LangGraph Workflow — [TODO]

- [ ] `app/ingestion/graph_builder.py`: Trích xuất `graph_nodes` & `graph_edges` (Pydantic phẳng, `evidence`, `confidence`, `source_document_id`, `source_page`)
- [ ] `app/retrieval/`: `graph_retriever.py` (PostgreSQL + `NetworkX`), `hybrid_retriever.py` (Context Fusion + khử trùng lặp)
- [ ] `app/nodes/`: `router.py`, `retriever.py`, `grader.py`, `rewrite.py` (`retry_count <= 2`), `generator.py` (bắt buộc citation `[file_name, page/slide]`)
- [ ] LangGraph `StateGraph` + **PostgreSQL Checkpointer** (`langgraph-checkpoint-postgres`, đồng bộ `Conversation.thread_id`)
- [ ] Script kiểm thử End-to-End Hybrid GraphRAG

---

## Lệnh hay dùng

```powershell
# Kích hoạt môi trường ảo & bật PostgreSQL Docker
.venv\Scripts\Activate.ps1
docker start cs-study-postgres

# Kiểm thử Phase 2
python -m scripts.test_chunker
python -m scripts.test_ingestion
python -m scripts.test_vector_rag

# Kiểm thử Batch 1
python -m scripts.test_language
python -m scripts.test_context_budget
python -m scripts.test_llm_singleton
python -m scripts.test_ingestion_atomic

# Kiểm thử DB & LLM Phase 1
python -m scripts.test_db_schema
python -m scripts.benchmark_llm
python -m scripts.test_phase1
```
