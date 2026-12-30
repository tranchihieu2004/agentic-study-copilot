# CS Study Copilot — Project Progress & TODO

> **Mục tiêu:** Dự án học thuật để thực hành **LangChain + LangGraph**, qua một trợ lý học tập cho tài liệu Khoa học Máy tính, dùng `Qwen3-8B` (`Q4_K_M`) và PostgreSQL + `pgvector`.

---

## Lộ trình: phần nào xong lúc nào

| Phần của dự án | Xong vào | Trạng thái |
| :--- | :--- | :--- |
| Nền tảng: database, chạy model Qwen, đọc tài liệu | 21/12/2026 | ✅ Xong |
| Hỏi đáp bằng tìm kiếm vector (LangChain) | 23/12/2026 | ✅ Xong |
| Luồng LangGraph cơ bản: tìm → chấm → trả lời | 26/12/2026 | ✅ Xong |
| Đồ thị khái niệm + truy xuất hybrid | 28/12/2026 | ✅ Xong bản đầu |
| Grader chấm từng đoạn | 29/12/2026 | ✅ Xong (`gate` là mặc định) |
| Từ chối đúng câu hỏi ngoài tài liệu | 29/12/2026 | ✅ Xong bản đầu (`gate`, mặc định) |
| LangGraph đầy đủ: router chọn vector / graph / hybrid | 29/12/2026 | ✅ Router xong bản đầu (tắt mặc định) |
| Bộ đánh giá 72 câu trên 4 môn | 29/12/2026 | ✅ Xong |
| Chốt `top_k` và kiểu truy hồi theo số đo | 30/12/2026 | ✅ Xong (vector, `top_k=4`) |
| Tạo quiz (LangGraph `interrupt()`) | 15/01/2027 | ⏳ Dự kiến |
| Test hội thoại nhiều lượt với model thật | 18/01/2027 | ⏳ Dự kiến (hội thoại đã có bản đầu) |
| README và báo cáo cuối | 22/01/2027 | ⏳ Dự kiến |

Ngày dự kiến là đề xuất, có thể xê dịch. Chi tiết từng phần ở các mục bên dưới.

---

## Môi trường & Thông số đã chốt (Local-first)

- **LLM:** `model/Qwen3-8B-Q4_K_M.gguf` (~5.03 GB) chạy qua `llama-cpp-python` (`ChatLlamaCpp`); đổi về Qwen2.5-7B bằng `LLM_MODEL_PATH`
  - `n_ctx=4096`, `n_threads=4`, `temperature=0.7` (thinking `0.6`, structured `0.1`), `max_tokens=512` (structured output: `256`, thinking `1024`), ngân sách prompt RAG `2500` token
  - **Benchmark Qwen3-8B:** decode `~3.4–4.0 tokens/s` (xem mục LLM Refactor). RAM chưa đo lại (số cũ của Qwen2.5-7B: `~6.3 GB` → `~7.5 GB`)
- **Database:** PostgreSQL 16.16 + `pgvector 1.0.0` chạy trong Docker container `cs-study-postgres` (port `5432`, volume `cs-study-postgres-data`, DB `cs_study_copilot`)
- **Embedding & OCR:** `intfloat/multilingual-e5-small` (384 dims, max 512 tokens) + OCR: `PaddleOCR` detection (`lang="vi"`) + `VietOCR` `vgg_seq2seq` recognition

---

## Phase 1 — Local Document Ingestion + PostgreSQL Setup & CPU Benchmark — [DONE — 21/12/2026 00:16]

> Mục này ghi phần nền tảng (core, DB, LLM runtime, benchmark); các bước ingestion được ghi chung trong mục Phase 2 theo thứ tự đã làm.
> **Benchmark lịch sử (`Qwen2.5-7B-Instruct`, mặc định thời Phase 1–2):** `3.04 tokens/s`; RAM tiến trình `~6.3 GB` (loaded) → `~7.5 GB` (generating).

- [x] **Cấu trúc thư mục & Dependencies:** `requirements.txt`, `.env.example`, `.env`, `.gitignore` *(20/12/2026 23:18)*
- [x] **Core Config & Database Connection:** `app/core/config.py`, `app/database/connection.py`, `app/database/session.py` *(20/12/2026 23:18)*
- [x] **LLM Runtime & Structured Output:** `app/llm/model.py`, `app/llm/prompts.py`, `app/llm/structured_output.py` *(20/12/2026 23:25 — chuyển sang `llama.cpp`)*
- [x] **Database Models, Alembic & Repositories:** *(21/12/2026 00:16)*
  - `app/database/models/` (`document.py`, `graph.py`, `conversation.py`) với `uq_document_course_hash`, `uq_document_page_number`, `uq_chunk_doc_idx`, `ix_chunks_embedding_hnsw`, `parent_chunk_id`, `section_path`, `content_type`, `token_count`, `CheckConstraint`s, `Conversation.thread_id`
  - `app/database/migrations/versions/`: `07062b723688_initial_schema.py`, `98c6c5305d46_add_constraints_hnsw_and_chunking_fields.py`, `a1b2c3d4e5f6_add_check_constraints.py`
  - `app/database/repositories/`: `course_repo.py`, `document_repo.py`, `chunk_repo.py`, `graph_repo.py`
- [x] **Kiểm thử Phase 1:** `scripts/benchmark_llm.py`, `scripts/test_phase1.py`, `scripts/test_db_schema.py` *(21/12/2026 00:16)*

---

## Phase 2 — PostgreSQL + pgvector Vector RAG — [DONE — 23/12/2026 19:18]

- [x] **Cấu hình & Repositories mở rộng:** *(23/12/2026 19:14)*
  - `app/core/config.py` & `.env.example`: đường dẫn `data/raw`, `data/parsed_md`, `data/extracted_images`, `data/ocr_cache`, `ocr_lang="vi"`, `enable_ocr_llm_description=False` (bật bằng `--describe-images`), `parser_version=1.1`, `parser_version`, `chunking_version`, `chunk_size_tokens=400`, `chunk_overlap_tokens=70`
  - `document_repo.py` (`get_by_file_path`, `delete_document_contents`, `get_pages_for_document`) & `chunk_repo.py` (`search_similar_with_scores`, `get_chunks_for_document`)
- [x] **Manifest & Hashing:** `app/ingestion/hash_store.py` (`compute_file_sha256`, `compute_bytes_sha256`, `ImageCacheStore`), `app/ingestion/manifest.py` (`evaluate_ingestion_action`: `skip` / `ingest_new` / `reprocess_all` / `rebuild_vectors`) *(23/12/2026 19:15)*
- [x] **Parsers & Vision/OCR:** *(23/12/2026 19:15)*
  - `app/ingestion/parser.py`: Parse `.pdf` (`pymupdf` + `pymupdf4llm`), `.docx` (`python-docx`), `.pptx` (`python-pptx`), `.md` sang Markdown từng trang + xuất `data/parsed_md/`
  - `app/ingestion/vision_processor.py`: Lọc icon/logo nhỏ, tỷ lệ dị biệt, ảnh đơn sắc, ảnh trùng SHA-256; lưu ảnh gốc tại `data/extracted_images/`
  - `app/ingestion/ocr_processor.py`: `PaddleOCR` lazy singleton (cache theo SHA-256 ảnh) + LLM (khi đó là `Qwen2.5-7B`) tạo mô tả text khi bật `--describe-images`, mặc định chỉ OCR (`<!-- DIAGRAM_OCR_START -->`)
- [x] **Chunking Nâng Cao (`app/ingestion/chunker.py`):** *(23/12/2026 19:16)*
  - Chia phân cấp theo đề mục Markdown (`#` → `##` → `###` → fallback Sliding Window `400` tokens, overlap `70` tokens)
  - Giữ nguyên khối `code`, `table` (lặp lại header khi bảng quá dài), `diagram_ocr`
  - Hỗ trợ Parent-Child (`parent_chunk_id`) + Contextual Header Injection + E5 prefix (`"passage: "` / `"query: "`)
- [x] **Vector Builder, Pipeline & Retrieval:** *(23/12/2026 19:17)*
  - `app/ingestion/vector_builder.py` (`LocalEmbedder` dùng `intfloat/multilingual-e5-small` CPU)
  - `app/ingestion/pipeline.py` (`ingest_file` transaction + rollback + ghi lỗi `IngestionMetadata`)
  - `app/retrieval/vector_retriever.py` (`VectorRetriever` thuần logic + mở rộng parent chunk) & `app/retrieval/rag_qa.py` (citation; từ Phase 4A, `answer_with_vector_rag` nằm ở `app/nodes/graph.py`)
- [x] **Kiểm thử Phase 2:** *(23/12/2026 19:18 — bổ sung `tools.py` lúc 19:30)*
  - `scripts/tools.py`: CLI + Interactive menu kiểm thử Phase 1 & 2 theo file cụ thể (`check`, `ingest`, `ask`, `inspect`)
  - `scripts/test_chunker.py` (**PASSED** trên CPU)
  - `scripts/test_ingestion.py` (chạy kiểm tra ingestion + incremental skip trên PostgreSQL)
  - `scripts/test_vector_rag.py` (kiểm tra pgvector HNSW + citation; khi đó chạy với Qwen2.5-7B)

---

## Hardening sau audit

### Batch 1 — [DONE — `36849df`]

- [x] Model chỉ load một lần, `temperature` / `max_tokens` theo từng lời gọi
- [x] Re-ingest an toàn: xử lý nặng trước, ghi DB trong một transaction
- [x] `rebuild_vectors` dùng đúng tên môn hiển thị
- [x] `--describe-images` thay cho `--no-ocr-llm` (mặc định chỉ OCR); `parser_version=1.1`
- [x] Ngân sách token cho prompt RAG; giới hạn trả lời `512` token
- [x] Trả lời theo ngôn ngữ câu hỏi; nhãn nguồn `[file, page N]`
- [x] Gọi LLM qua `ChatPromptTemplate` + LCEL

### Batch 2 — [DONE — `c2c1501`]

- [x] `chunking_version=1.1`: đếm token bằng tokenizer thật của `multilingual-e5-small` (gồm header + `"passage: "`, <=512, lớn nhất đo được 510/512); tách khối `code`/`diagram_ocr` quá lớn (audit #4)
- [x] `heading_stack` giữ qua ranh giới trang PDF (audit #7)
- [x] Embedder offline (`local_files_only=True`)

### Batch 2.5 — OCR tiếng Việt — [DONE — `c746d9c`]

- [x] `parser_version=1.2`: PaddleOCR detection (`enable_mkldnn=False`) + VietOCR `vgg_seq2seq` offline (`scripts/download_ocr_models.py`, ~90 MB); cache OCR cũ bị bỏ qua
- [x] `vietocr` cài bằng `--no-deps` (+ `torchvision 0.29.2`, `einops`, `gdown`); cảnh báo `pip check` về pin của VietOCR là bình thường
- [x] Nạp lại `Imbalanced Data.pdf`: 51.52s, không lỗi

### Batch 3 — Retrieval & adapter — [DONE — `5d7a3ac`]

- [x] `pgvector 1.0.0`: `SET LOCAL hnsw.iterative_scan = relaxed_order`, sắp lại theo distance (audit #5)
- [x] `scripts/measure_e5_scores.py` (audit #6). Kết quả OS101: positive mọi hit `0.816–0.884`, top-1 `0.834–0.884`; negative top-1 `0.770–0.863` (câu "Banker" `0.863`, "phở bò" `0.814`; tiếng Việt cao hơn tiếng Anh ~`+0.03`). `rag_min_score` giữ `None`; `0.80` chỉ là ứng viên lọc thô, không thay được `Grader`
- [x] Citation DOCX theo `section_path` + chặn ngoặc thừa (audit #8); `--doc-id` áp dụng cho RAG đầy đủ
- [x] Adapter LangChain `Document`: `app/retrieval/documents.py`

### Batch 4 — Structured output GBNF — [DONE — `4395158`]

- [x] `invoke_structured()` dùng `grammar=` làm đường chính, `max_tokens=256`, 3 lần thử, fallback tool/JSON; chữ ký `(llm, schema, prompt, ...)` giữ nguyên (audit #9)
- [x] `spike_grammar --run-model` (lịch sử, `Qwen2.5-7B`): grammar đúng ngay lần đầu `5/5`, `0` retry, `897` prompt token (cũ `1226`, -26.8%), `101.6s` (so với `156.8s`, CPU dao động; cần xác nhận baseline); plain lỗi `4/5` do `max_length=120`

### Lưu ý & backlog nhỏ

- [x] `temperature=0`: retry phân biệt `finish_reason="length"` với lỗi validation và gửi phản hồi lỗi (`80b774a`)
- [ ] `langchain-community` đã archived; pin `0.4.2`, chỉ import trong `app/llm/` (`model.py`, `structured_output.py`; ngoài ra có `scripts/spike_grammar.py`)
- [ ] Citation DOCX chưa thử với file `.docx` thật
- [ ] Kiểm tra `rag_min_score=0.80` trên môn chỉ có tiếng Anh trước khi đặt trong `.env`
- [ ] Thẩm mỹ: `**` / khoảng trắng PDF còn trong `section_path`, dòng header lặp giữa chunk heading và chunk text đầu, ngoặc thừa do model 7B
- [ ] Kiểm tra output OCR tiếng Việt của sơ đồ trước khi bật `--describe-images`

---

## LLM Refactor: Qwen3-8B & `LLM_BACKEND` — [DONE — `80b774a`]

> `refactor(llm): switch local default to Qwen3-8B and add LLM_BACKEND switch`

- [x] Mặc định `Qwen3-8B-Q4_K_M`; chat handler riêng cho `<think>` (thinking tắt mặc định, điền sẵn khối rỗng, GBNF luôn ở chế độ này); `LLM_TEMPERATURE=0.7`, thinking `0.6`; công tắc `LLM_BACKEND=llamacpp|api` chỉ nằm trong `app/core/config.py` + `app/llm/`
- [x] Đã kiểm chứng trên i3-1125G4 (người dùng chạy):
  - `spike_qwen3 --run-model` structured: `valid=5/5`, `first_try=5`, `retries=0`, `prompt_tok=917`, `output_tok=145`, `115.0s`, `1.26 tok/s` (đo với schema còn trường `reason`)
  - thinking tắt: `prompt_tok=26`, `output_tok=28`, `8.3s`, `3.38 tok/s`, `reasoning_chars=0`, không lộ thẻ
  - thinking bật: `prompt_tok=22`, `output_tok=363`, `90.4s`, `4.02 tok/s`, `reasoning_chars=1638`, không lộ thẻ
  - `test_llm_singleton`: PASSED (`loads=1`, chat `temp=0.7`, structured `max_tokens=[256,256,256]`, prompt token đếm `58` = llama.cpp `58`)

---

## Phase 4A — LangGraph Vector-only Workflow — [DONE — 26/12/2026 13:05]

> Làm trước Phase 3 để Grader theo lô chặn được câu CS ngoài tài liệu trước khi thêm Knowledge Graph.

### Kiến trúc
- [x] `prepare -> retrieve -> grade -> generate`; `rewrite` có điều kiện; `fallback` thuần Python (`insufficient_context_reply`, 0 lần gọi LLM). Chưa có Router node; `messages` để Phase 5
- [x] `rewrite`: mặc định `max_rewrites=0` (`--max-rewrites 1` để thử, tối đa 2); không ra chunk ID mới thì không chấm lại; chấm, trả lời, trích dẫn theo câu hỏi gốc
- [x] `BatchGradeOutput` (không còn `reason`) và `RouterOutput` trong `app/llm/schemas.py`
- [x] `AgentState` chỉ chứa dict thường (`asdict(RetrievedChunk)`); `prepare` xóa trạng thái của lượt trước; `thinking` / `max_rewrites` truyền theo từng lần chạy
- [x] `PostgresSaver` kết nối bằng `psycopg.conninfo.make_conninfo`; Alembic `env.py` có `include_name` bỏ qua bảng checkpoint; `ConversationRepository` cho `Conversation.thread_id`
- [x] `prompt_budget()` tính cả giới hạn thinking; câu trả lời rỗng sau `</think>` được báo rõ
- [x] `tools ask` và `scripts/test_vector_rag.py` chạy qua graph (`app/nodes/graph.py`); đã bỏ `answer_with_vector_rag` không có Grader; `tools ask --top-k` tối đa 8; danh sách nguồn ghi `Sources consulted` (dòng nối vào câu trả lời tiếng Việt: `Nguồn đã tra cứu`)

### Kết quả đã kiểm chứng (i3-1125G4, `Qwen3-8B-Q4_K_M`, Docker `cs-study-postgres`; chạy với model thật do người dùng thực hiện)
Định dạng token: `prompt/output`.

- [x] `alembic check` sạch; `scripts/test_langgraph_offline.py`: 31 kiểm tra PASSED
- [x] `OS101` "What is undersampling?": `73.0s` — retrieve `0.1s` (3 hit, top `0.834`); grade `27.1s` (372/13, giữ 3); generate `45.8s` (511/32)
- [x] cùng câu, `--think`: `126.6s` — retrieve `0.1s`; grade `27.6s` (372/13, giữ 3); generate `98.9s` (507/290), không lộ thẻ
- [x] `OS101` "Giải thích thuật toán Banker.": `26.2s` — top `0.863`; grade `25.9s` (346/6, giữ 0), từ chối. Với `--max-rewrites 1`: `68s`, vẫn từ chối
- [x] `CS101` TCP tiếng Anh (top `0.787`): `19.2s` — grade `18.9s`, giữ 0, từ chối
- [x] `CS101` TCP tiếng Việt (top `0.809`): `23.4s` — grade `23.1s`, giữ 0, từ chối

**Nguyên nhân gốc (đường không có Grader):** `test_vector_rag` trượt cả hai câu TCP ở `temp=0.7` (VI `62s`/155 tok, EN `43s`/116 tok) VÀ ở `temp=0.1` (VI `70s`/195 tok, EN `49s`/143 tok). Tài liệu CS101 không nhắc TCP: Qwen3-8B trả lời bằng kiến thức sẵn có, bỏ qua yêu cầu từ chối. Chỉ hạ temperature không sửa được (chưa so sánh với Qwen2.5).

**`test_vector_rag` qua graph: PASSED (6/6 + không có hit).** Số `prompt/output` do script tính từ kết quả, không phải số token LLM thực dùng (dòng bị từ chối không gọi generator):

| Câu | Thời gian | tok | Ghi chú |
| :--- | :--- | :--- | :--- |
| Dijkstra (VI) | `64s` | 275/77 | chỉ trang 2 |
| Binary Search (VI) | `62s` | 312/24 | |
| `binary search la gi` | `75s` | 308/56 | |
| Binary Search + Dijkstra (EN) | `81s` | 382/39 | trang 1 + 2 |
| TCP (VI) | `28s` | 181/15 | từ chối |
| TCP (EN) | `27s` | 144/12 | từ chối |

### Giới hạn đã biết
- [ ] Grader lỗi thì cho qua toàn bộ đoạn (fail-open): câu ngoài tài liệu vẫn có thể bị bịa trong trường hợp đó
- [ ] `rewrite` chưa được thử với câu trả lời được nhưng lệch từ ngữ
- [ ] Trích dẫn trong câu tiếng Việt đôi khi lặp lại dòng `Nguồn đã tra cứu`
- [x] Chưa có `messages`: đã bổ sung ở Phase 5 (`tools chat`) *(29/12/2026)*

---

## Phase 3 — Knowledge Graph + GraphRAG — [v1 xong; Phase 3D đang làm]

### 3A–3B: schema và graph builder — [DONE — 27/12/2026]
- [x] Migration `b3f1c9a2d7e4`: đồ thị theo môn, alias, mention, checkpoint, quyết định gộp entity
- [x] `app/ingestion/graph_builder.py` + `graph_rules.py`: trích xuất theo segment, judge cạnh và judge gộp, `--resume`, publish theo từng tài liệu ([thiết kế](docs/phase3b_graph_builder_design.md))
- [ ] Chưa dựng trọn môn nào bằng builder local (mới thử trên đoạn mẫu)

### 3C (v1): Entity ↔ Chunk + hybrid — [DONE — 28/12/2026 18:15]
- [x] Chốt đồ thị tối giản Entity ↔ Chunk + alias VI ↔ EN; hoãn typed relations (thử lại relation extraction đúng 0/4 cạnh)
- [x] `scripts/import_entity_graph.py`: nạp đồ thị trích xuất trên Colab cho 4 môn (359 / 384 / 339 / 167 entity)
- [x] `graph_retriever.py` + `hybrid_retriever.py` (weighted RRF, giữ 3 hạng đầu của vector), `scripts/ab_retrieval.py`
- [x] A/B trên 15 câu `hoc_sau`: Recall@8 `0.833 → 0.939`, MRR@8 giữ `0.867` (chỉnh trọng số trên cùng bộ câu)
- [x] So vector và hybrid trọn đến câu trả lời trên cả 4 môn: hybrid lấy được nhiều trang chuẩn hơn nhưng lọt nhiều câu ngoài tài liệu hơn, nên vẫn mặc định vector (chọn bằng `RAG_RETRIEVER=hybrid`) *(30/12/2026)*

### 3D: chất lượng grader và từ chối — [ĐANG LÀM]
- [x] Grader `pointwise` (điểm 0–3, giữ từ 2), bật bằng `RAG_GRADER=pointwise` *(29/12/2026)*
- [x] `temperature=0.0` cho bước chấm và bước trả lời không thinking
- [x] Đánh giá 32 câu: chạy trọn ở `top_k=4`, từ chối đúng câu ngoài tài liệu `6/14` (batch) → `13/14` (pointwise); trang chuẩn giữ được ở bước chấm `17/18` → `13/18` (chi tiết: README mục 6)
- [x] Thử ngưỡng điểm E5: loại, vì hai phân bố chồng lên nhau
- [x] Chế độ `gate` (`RAG_GRADER=gate`): từ chối đúng `13/14`, gọi chấm 1,7 lần cho câu trả lời được; đo bằng `scripts/eval_refusal.py` *(29/12/2026)*
- [x] Chọn `gate` làm grader mặc định: chấp nhận chặn nhầm `2/18` thay vì `1/18` để từ chối đúng `13/14` *(29/12/2026)*
- [ ] `groundedness check` sau khi sinh câu trả lời
- [ ] Sửa lỗi ở `top_k=4`: loại đoạn cha sau khi truy xuất làm thiếu đoạn
- [ ] Giảm số câu `gate` chặn nhầm và câu ngoài tài liệu còn lọt (không sa lầy vào chỉnh grader)
- [x] Thêm câu ngoài tài liệu cho 3 môn còn lại; bộ đánh giá 72 câu (36 trả lời được, 36 ngoài tài liệu) *(29/12/2026)*
- [x] Chốt vector `top_k=4`: từ chối đúng `33/36`, trả lời `28/36` (chi tiết: README mục 6.9) *(30/12/2026)*

---

## Phase 4B — Full LangGraph Agent Workflow — [ĐANG LÀM — phần còn lại chưa xếp lịch]

- [x] Cắm entity/hybrid retriever vào node `retrieve` (`RAG_RETRIEVER=vector|hybrid|router`) *(29/12/2026)*
- [x] Router `vector|graph|hybrid` bằng LLM; đo trên 15 câu kém hơn luôn dùng hybrid nên tắt mặc định *(29/12/2026)*
- [ ] Evidence Validation
- [x] Thử `rewrite` trên 5 câu (một lần): cứu 0/2 câu chặn nhầm nên giữ `max_rewrites=0` *(29/12/2026)*
- [ ] Xem lại hành vi fail-open của Grader
- [ ] Script kiểm thử End-to-End Hybrid GraphRAG

---

## Phase 5 — Memory, Study Features & Evaluation — [ĐANG LÀM — đến 22/01/2027]

- [x] `messages` + viết lại câu hỏi nối tiếp, lệnh `tools chat` *(29/12/2026)*
- [ ] Summarizer cho hội thoại dài (hiện chỉ đọc 2 lượt gần nhất)
- [ ] Quiz (subgraph: người học gõ chủ đề, `interrupt()`, code chấm đáp án và gắn trích dẫn)
- [ ] Test hội thoại nhiều lượt với model thật
- [ ] (Tùy chọn) cờ `skip_grade` để so sánh A/B baseline với graph có Grader (chưa tồn tại)
- [x] Bộ đánh giá 72 câu và so sánh cấu hình truy hồi *(30/12/2026)*
- [ ] Chấm nội dung câu trả lời theo ý chính; README và báo cáo cuối kèm sơ đồ LangGraph
- [ ] (Tùy chọn) `tsvector`/BM25: A/B hiện tại chưa cho thấy BM25 giúp ích trên `hoc_sau`

---

## Lệnh hay dùng

Trên Linux dùng `source .venv/bin/activate`; các lệnh `python` bên dưới giống nhau.

```bash
# Kích hoạt môi trường ảo & bật PostgreSQL Docker
source .venv/bin/activate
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

# Kiểm thử Phase 3
python -m scripts.test_graph_rules
python -m scripts.test_graph_builder
python -m scripts.test_hybrid_retriever
python -m scripts.test_import_entity_graph
python -m scripts.ab_retrieval -c hoc_sau

# Kiểm thử Phase 4A
python -m scripts.test_langgraph_offline
python -m scripts.test_langgraph_rag --setup
python -m scripts.test_langgraph_rag -c OS101 -q "What is undersampling?"
python -m scripts.test_langgraph_rag -c OS101 -q "What is undersampling?" --think
python -m scripts.test_langgraph_rag -c OS101 -q "Giải thích thuật toán Banker." --max-rewrites 1
python -m scripts.test_langgraph_rag --resume --thread-id <id>
python -m scripts.tools ask -q "What is Binary Search?" -c CS101 --top-k 4   # tối đa 8
python -m scripts.tools chat -c hoc_sau                                      # hỏi nối tiếp
python -m scripts.eval_refusal --grader gate --top-k 4                      # đo từ chối
RAG_RETRIEVER=hybrid python -m scripts.eval_refusal --top-k 8              # so hybrid
```
