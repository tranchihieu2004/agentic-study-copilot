# CS Study Copilot — Local-First Agentic Hybrid GraphRAG Assistant

> **Mục tiêu:** Trợ lý học tập cho tài liệu **Khoa học Máy tính (PDF, Word `.docx`, Slides `.pptx`, Markdown)**, chạy **local-first, mặc định offline** bằng **Qwen3-8B (GGUF, llama.cpp)**, dùng **PostgreSQL (`pgvector` + Graph tables + Checkpointer)** làm trung tâm dữ liệu và **LangChain + LangGraph** để điều phối.

**Trạng thái:** Phase 1, Phase 2, LLM Refactor và Phase 4A đã xong (Phase 4A: đã kiểm chứng, chờ commit). Việc tiếp theo là **Phase 3 — Knowledge Graph + GraphRAG**. Chi tiết và số đo: [TODO.md](TODO.md).

---

## 1. Nguyên tắc cốt lõi & Ràng buộc phần cứng

### Nguyên tắc bắt buộc (Local-first)
- **LLM mặc định:** `Qwen3-8B` `Q4_K_M` chạy local qua **llama.cpp** (`llama-cpp-python`). Đổi về `Qwen2.5-7B-Instruct` bằng `LLM_MODEL_PATH`.
- **API là tùy chọn:** `LLM_BACKEND=llamacpp|api` (mặc định `llamacpp`). Key chỉ lấy từ biến môi trường / `.env`, không hardcode, không commit. Không tính năng nào bắt buộc dùng API.
- **Riêng tư:** Ở chế độ mặc định, tài liệu không rời máy. Ở chế độ `api`, câu hỏi và nội dung tài liệu **được gửi ra ngoài**. Chế độ này cần `pip install langchain-openai` và chưa được thử với endpoint thật.
- **Model phụ trợ (chạy local):** Embedding `intfloat/multilingual-e5-small`; OCR gồm `PaddleOCR` (detection) + `VietOCR` `vgg_seq2seq` (recognition).

### Phần cứng mục tiêu & Chiến lược tối ưu CPU
- **CPU:** Intel Core i3-1125G4 | **RAM:** 20GB | **GPU:** Không có GPU rời.
- Quantization `Q4_K_M`, `n_ctx=4096`, `n_threads=4`.
- Model chỉ nạp một lần cho mỗi process.
- Giữ prompt ngắn, JSON schema phẳng; vòng lặp agent tối đa `2` lần.

---

## 2. Tech Stack

| Thành phần | Công nghệ |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **LLM** | `Qwen3-8B-Q4_K_M.gguf` (~5.03 GB) |
| **LLM Runtime** | `llama-cpp-python` qua `ChatLlamaCpp` (`langchain-community==0.4.2`, đã archived) |
| **Orchestration** | LangChain + LangGraph |
| **Embedding** | `intfloat/multilingual-e5-small` (local) |
| **Main Database** | **PostgreSQL** (Source of Truth) |
| **Vector Search** | **`pgvector`** (không dùng ChromaDB) |
| **Graph Processing** | NetworkX (Phase 3) |
| **Graph Persistence** | PostgreSQL (`graph_nodes`, `graph_edges`) |
| **LangGraph Checkpoint** | `PostgresSaver` (không dùng SQLite) |
| **Parsing** | `PyMuPDF4LLM`, `python-docx`, `python-pptx` |
| **OCR & Image Processing** | `PaddleOCR` + `VietOCR` + OpenCV + Pillow |
| **Structured Output** | Pydantic v2 + GBNF grammar của llama.cpp |
| **ORM & Migration** | SQLAlchemy + Alembic |
| **API / UI (giai đoạn sau)** | FastAPI + Streamlit hoặc React |

---

## 3. Kiến trúc hệ thống

### A. LLM Runtime (`app/llm/`)
- `model.py`: một instance duy nhất. `get_llm()` cho lời gọi thường; `invoke_text(..., thinking=True)` khi cần suy luận; `strip_thinking()` tách phần `<think>`.
- **Thinking của Qwen3:** `llama-cpp-python` không truyền `enable_thinking`, nên dự án có chat handler riêng. Khi tắt thinking (mặc định), prompt được điền sẵn khối `<think></think>` rỗng; structured output (GBNF) luôn ở chế độ này.
- **Sampling:** `LLM_TEMPERATURE=0.7` (không thinking), `LLM_THINKING_TEMPERATURE=0.6`, `LLM_STRUCTURED_TEMPERATURE=0.1`.
- **Giới hạn output:** câu trả lời `512` token, structured `256` token mỗi lần thử, thinking `1024` token.
- `structured_output.py`: `invoke_structured(llm, schema, prompt, ...)` dùng `grammar=` sinh từ Pydantic schema; schema không chuyển được thì fallback sang tool/JSON.
- `schemas.py`: `RouterOutput`, `BatchGradeOutput`. `prompts.py`: prompt và helper ngôn ngữ (không gọi LLM).

### B. Database (PostgreSQL là Source of Truth)
1. **Dữ liệu nghiệp vụ:** `courses`, `documents`, `document_pages`, `chunks`, `conversations`, `messages`, `ingestion_metadata`. *(Giai đoạn sau, tùy chọn: `users`, `learning_memory`, `quizzes`, `quiz_results`.)*
2. **Vector Search (`pgvector`):** embedding nằm trong bảng `chunks`; lọc theo `course_id`, `document_id`, `page`.
3. **Knowledge Graph:**
   - `graph_nodes`: `id`, `node_type`, `canonical_name`, `description`, `metadata`.
   - `graph_edges`: `id`, `source_node_id`, `target_node_id`, `relationship_type`, `evidence`, `confidence`, `source_document_id`, `source_page`.
   - `NetworkX` chỉ dùng trong RAM khi cần duyệt đồ thị.
4. **LangGraph Checkpoint:** bảng riêng do `PostgresSaver.setup()` tạo, không có SQLAlchemy model; Alembic được cấu hình để bỏ qua chúng. `Conversation.thread_id` là `thread_id` của LangGraph.

### C. Hybrid Local Ingestion
```text
[PDF / DOCX / PPTX / MD]
        │
        v
[Manifest / SHA-256 Hash Check] ──> File & pipeline không đổi thì Skip
        │
        v
[Document Parser]
        ├── Text / Table / List / Code ──> Markdown
        │
        └── Images / Diagrams / Charts
                  │
                  v
           [Lọc logo, icon nhỏ, ảnh trùng]
                  │
                  v
           [PaddleOCR det + VietOCR] (cache theo hash ảnh)
                  │
                  v
           [Qwen mô tả ảnh: TÙY CHỌN, --describe-images]
                  │
                  v
              Markdown
                  │
                  v
         [Chunking + Embedding]
                  │
                  v
            [PostgreSQL / pgvector] (Transaction + Rollback)
```
- **Không** đưa ảnh trực tiếp vào LLM (model text-only).
- OCR không đảm bảo hiểu mũi tên hay sơ đồ phức tạp, nên luôn **lưu ảnh gốc + metadata**.

### D. Incremental Ingestion Manifest
Ví dụ minh họa:
```json
{
  "file_name": "Operating_System.pdf",
  "file_hash": "sha256_hash",
  "parser_version": "1.2",
  "chunking_version": "1.1",
  "embedding_model": "intfloat/multilingual-e5-small",
  "llm_model": "qwen3:8b",
  "status": "completed",
  "chunks_count": 125
}
```
- **Skip** nếu `file_hash` và các version pipeline không đổi.
- **Reprocess** khi đổi file, parser hoặc chunking; **Rebuild Vector Index** khi đổi embedding model. *(Phase 3: Rebuild Graph khi đổi LLM hoặc prompt trích xuất.)*
- Ghi PostgreSQL trong một **transaction + rollback**.

### E. Knowledge Graph Schema (Phase 3)
- **Node Types:** `Course`, `Lecture`, `Page/Slide`, `Concept`, `Algorithm`, `DataStructure`, `Example`.
- **Relationships:** `CONTAINS`, `EXPLAINS`, `REQUIRES`, `DEPENDS_ON`, `IMPLEMENTS`, `SOLVES`, `PREVENTS`, `CONTRASTS_WITH`, `RELATED_TO`.
- **Chất lượng:** chuẩn hóa `canonical_name`; mọi edge **bắt buộc có `evidence`, `confidence`, `source_document_id`, `source_page`**.

### F. LangGraph Workflow

**Hiện tại (Phase 4A, chỉ vector)** — `app/nodes/graph.py`:
```text
START → prepare → retrieve → grade ──(có đoạn liên quan)──> generate → END
                     ^          │
                     │          ├──(không, còn lượt)──> rewrite ──┐
                     │          └──(không, hết lượt)──> fallback → END
                     └────────────────────────────────────────────┘
```
- `prepare` xóa trạng thái của lượt trước trên cùng `thread_id`.
- `grade` chấm tất cả đoạn trong **một** lần gọi LLM; không có hit thì bỏ qua.
- `rewrite` mặc định tắt (`max_rewrites=0`). Nếu không ra chunk ID mới thì không chấm lại. Câu viết lại chỉ dùng để tìm kiếm; chấm, trả lời và trích dẫn theo câu hỏi gốc.
- `fallback` là câu trả lời cố định bằng Python (0 lần gọi LLM).
- Chưa có Router node và chưa lưu `messages`.
- `tools ask` cũng chạy qua graph này: **không còn đường hỏi đáp nào bỏ qua Grader**, vì Qwen3-8B tự trả lời câu ngoài tài liệu dù prompt yêu cầu từ chối.

**Mục tiêu (Phase 4B):**
```text
[User Query] → [Router: vector | graph | hybrid] → [Retrieval] → [Context Fusion]
             → [Grader / Rewrite] → [Evidence Validation] → [Generator] → [Answer + Citations]
```
- **Dùng LLM:** Router (ưu tiên rule-based), Graph Extractor, Grader, Rewrite, Generator, Summarizer, Quiz Generator.
- **Thuần logic:** Retrieval, Context Fusion, Metadata Filtering, Evidence Validation cơ bản, Citation Formatting.

---

## 4. Cấu trúc thư mục

```text
app/
├── core/config.py
├── database/     connection.py, session.py, checkpointer.py, models/, repositories/, migrations/
├── llm/          model.py, prompts.py, schemas.py, structured_output.py
├── ingestion/    hash_store, manifest, parser, vision_processor, ocr_processor,
│                 chunker, vector_builder, pipeline
├── retrieval/    vector_retriever, context_builder, citations, rag_qa, documents
└── nodes/        state, retriever, grader, rewrite, generator, graph
scripts/          tools.py, test_*.py, spike_*.py, benchmark_llm.py,
                  measure_e5_scores.py, download_ocr_models.py
data/             raw/, parsed_md/, extracted_images/, ocr_cache/
model/            file GGUF và vietocr/ (không nằm trong git)
```
Chưa có: `ingestion/graph_builder.py`, `retrieval/graph_retriever.py`, `retrieval/hybrid_retriever.py` (Phase 3); `nodes/router.py`, Evidence Validation (Phase 4B); memory và evaluation (Phase 5).

---

## 5. Cài đặt & sử dụng (Windows + PowerShell)

### Chuẩn bị
Cần PostgreSQL 16 + `pgvector` (dự án dùng container Docker `cs-study-postgres`) và file `model/Qwen3-8B-Q4_K_M.gguf`.

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps vietocr==0.3.13    # --no-deps để không hạ cấp Pillow
python -m scripts.download_ocr_models    # ~90 MB, cần mạng một lần
docker start cs-study-postgres
copy .env.example .env                   # chỉ khi chưa có .env; chỉnh theo máy
alembic upgrade head
python -X utf8 -m scripts.test_langgraph_rag --setup   # tạo bảng checkpoint, một lần
```
Embedding model cũng cần được tải về cache Hugging Face một lần khi có mạng.

### Nạp tài liệu và hỏi đáp
```powershell
python -m scripts.tools ingest -f data/raw/file.pdf -c CS101
python -X utf8 -m scripts.tools ask -q "What is Binary Search?" -c CS101   # --doc-id N, --top-k (tối đa 8)
python -m scripts.tools inspect -c CS101
```

### LangGraph (in thời gian và token từng node)
```powershell
python -X utf8 -m scripts.test_langgraph_rag -c OS101 -q "What is undersampling?"
python -X utf8 -m scripts.test_langgraph_rag -c OS101 -q "What is undersampling?" --think
python -X utf8 -m scripts.test_langgraph_rag -c OS101 -q "Giải thích thuật toán Banker." --max-rewrites 1
python -X utf8 -m scripts.test_langgraph_rag -c OS101 -q "What is undersampling?" --thread-id demo
python -X utf8 -m scripts.test_langgraph_rag --resume --thread-id demo   # chỉ khi lượt chạy bị ngắt giữa chừng
```
`-c` mặc định là `OS101`; `--top-k` mặc định `5`, tối đa `8`. `--think` chỉ bật suy luận cho bước trả lời.

### Kiểm thử
```powershell
python -m scripts.test_langgraph_offline   # LLM giả, không cần DB
python -X utf8 -m scripts.test_vector_rag  # model thật; cần chạy test_ingestion trước
```

---

## 6. Kết quả đã kiểm chứng (Phase 4A)

Đo trên i3-1125G4 với `Qwen3-8B-Q4_K_M`, chưa tính thời gian nạp model (~8s):

| Câu hỏi | Kết quả | Tổng thời gian |
| :--- | :--- | :--- |
| `OS101` "What is undersampling?" | đúng, có trích dẫn | 73.0s |
| như trên, `--think` | đúng, không lộ thẻ `<think>` | 126.6s |
| `OS101` "Giải thích thuật toán Banker." | Grader từ chối | 26.2s |
| `CS101` "How does the TCP three-way handshake work?" | Grader từ chối | 19.2s |
| `CS101` câu TCP bằng tiếng Việt | Grader từ chối | 23.4s |

`scripts/test_vector_rag.py` qua graph: PASSED (6/6 và trường hợp không có hit). 31 kiểm tra offline: PASSED. `alembic check`: sạch.

**Giới hạn đã biết**
- Grader lỗi thì cho qua toàn bộ đoạn, khi đó model có thể bịa câu trả lời cho câu ngoài tài liệu.
- Chưa kiểm chứng `rewrite` với câu hỏi trả lời được nhưng lệch từ ngữ.
- Câu trả lời tiếng Việt đôi khi lặp lại dòng `Nguồn đã tra cứu`.

---

## 7. Lộ trình triển khai (5 Phases)

Thứ tự thực hiện: Phase 1 → Phase 2 → LLM Refactor → **Phase 4A** → Phase 3 → Phase 4B → Phase 5. Phase 4A làm trước Phase 3 để Grader theo lô chặn câu ngoài tài liệu trước khi thêm Knowledge Graph.

- [x] **Phase 1 — Local Document Ingestion + PostgreSQL Setup & CPU Benchmark**
- [x] **Phase 2 — PostgreSQL + `pgvector` Vector RAG**
- [x] **LLM Refactor** (`80b774a`): mặc định `Qwen3-8B`, công tắc `LLM_BACKEND`
- [x] **Phase 4A — LangGraph Vector-only Workflow** (đã kiểm chứng, chờ commit)
- [ ] **Phase 3 — Knowledge Graph + GraphRAG** *(tiếp theo)*
  - Trích xuất node/edge bằng GBNF schema phẳng, có `evidence` & `confidence`.
  - Lưu `graph_nodes` / `graph_edges`, `NetworkX` multi-hop, Hybrid Retrieval + Context Fusion.
- [ ] **Phase 4B — Full LangGraph Agent Workflow**
  - Cắm KG/hybrid retriever vào node `retrieve` sẵn có; thêm Router `vector|graph|hybrid` (rule-based hoặc LLM).
  - Evidence Validation; thử `rewrite` với câu lệch từ ngữ; xem lại hành vi fail-open của Grader.
- [ ] **Phase 5 — Memory, Study Features & Evaluation**
  - `messages` / Summarizer, Quiz Generator.
  - Tùy chọn cờ `skip_grade` để so sánh A/B baseline với graph có Grader.
  - Đánh giá trên 50–100 câu hỏi (Definition, Factual, Comparison, Multi-hop, Cross-course, Summary, Quiz, Unanswerable): `Recall@K`, `MRR`, `Faithfulness`, `Citation Accuracy`, `Latency`, `RAM/CPU`, `Tokens/s`.
