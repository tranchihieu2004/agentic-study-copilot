# CS Study Copilot — Local-Only Agentic Hybrid GraphRAG Assistant

> **Mục tiêu:** Xây dựng hệ thống trợ lý học tập chạy **100% Local & Offline** (không phụ thuộc API Cloud) cho tài liệu **Khoa học Máy tính (PDF, Word `.docx`, Slides `.pptx`)**, sử dụng **Qwen2.5-7B-Instruct** làm LLM duy nhất, **PostgreSQL (`pgvector` + Graph tables + Checkpointer)** làm trung tâm dữ liệu, và **LangChain + LangGraph** để điều phối luồng Agentic Hybrid GraphRAG.

---

## 1. Nguyên tắc cốt lõi & Ràng buộc phần cứng

### Nguyên tắc bắt buộc (Local-Only)
- **LLM duy nhất:** `Qwen2.5-7B-Instruct` chạy local qua **Ollama** hoặc **llama.cpp**.
- **Không dùng dịch vụ Cloud:** Không sử dụng Gemini API, OpenAI API hay bất kỳ LLM API bên ngoài nào. Không yêu cầu API Key.
- **Bảo mật & Offline:** Không gửi tài liệu/dữ liệu cá nhân ra ngoài. Hệ thống hoạt động offline sau khi đã tải đủ model và dependencies.
- **Model phụ trợ (chạy local):** Chỉ sử dụng model chuyên dụng cho **Embedding** (`intfloat/multilingual-e5-small`) và **OCR** (`PaddleOCR`).

### Phần cứng mục tiêu & Chiến lược tối ưu CPU
- **CPU:** Intel Core i3-1125G4 | **RAM:** 20GB | **GPU:** Không có GPU rời.
- **Tối ưu suy luận CPU bắt buộc:**
  - Dùng bản quantization phù hợp (ưu tiên `Q4_K_M` trên Ollama / llama.cpp).
  - **Benchmark thực tế tốc độ token/s** ở Phase 1 trước khi chốt `num_ctx` (khuyến nghị khởi điểm `2048`–`4096` để tránh nghẽn RAM/CPU).
  - Bật `keep_alive` trong Ollama để không phải nạp/xả model liên tục giữa các node LangGraph.
  - Giữ prompt và JSON schema của `Router` / `Grader` **cực ngắn và phẳng** để giảm số token sinh ra.

---

## 2. Tech Stack

| Thành phần | Công nghệ |
| :--- | :--- |
| **Language** | Python 3.11+ |
| **LLM** | `Qwen2.5-7B-Instruct` (`Q4_K_M`) |
| **LLM Runtime** | Ollama (`langchain-ollama`) hoặc `llama.cpp` |
| **Orchestration** | LangChain + LangGraph |
| **Embedding** | `intfloat/multilingual-e5-small` (local) |
| **Main Database** | **PostgreSQL** (Source of Truth) |
| **Vector Search** | **`pgvector`** (tích hợp trong PostgreSQL, **không dùng ChromaDB**) |
| **Graph Processing** | NetworkX (phân tích thuật toán, đường đi, subgraph) |
| **Graph Persistence** | PostgreSQL (`graph_nodes`, `graph_edges`) |
| **LangGraph Checkpoint** | PostgreSQL Checkpointer (**không dùng SQLite**) |
| **PDF / DOCX / PPTX Parsing** | `PyMuPDF4LLM`, `python-docx`, `python-pptx` (`Docling` tùy chọn) |
| **OCR & Image Processing** | `PaddleOCR` + OpenCV + Pillow |
| **Schema Validation** | Pydantic v2 (`with_structured_output`) |
| **ORM & Migration** | SQLAlchemy + Alembic |
| **API / UI (giai đoạn sau)** | FastAPI + Streamlit hoặc React |

---

## 3. Kiến trúc hệ thống

### A. LLM Runtime (`app/llm/`)
- `model.py`: Khởi tạo và quản lý duy nhất instance `Qwen2.5-7B-Instruct` (cấu hình `temperature`, `num_ctx`, `keep_alive`).
- `prompts.py`: Quản lý prompt tối giản, rõ ràng cho từng tác vụ (Router, Graph Extractor, Grader, Rewrite, Generator, Summarizer, Quiz, OCR Description).
- `structured_output.py`: Xử lý JSON output, Pydantic validation (schema phẳng) kèm cơ chế fallback/retry nhẹ phòng lỗi sinh JSON của model 7B local.

```python
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0.1,
    num_ctx=4096,
    keep_alive="15m",
)
```

### B. Database Architecture (PostgreSQL là Source of Truth)
1. **Dữ liệu nghiệp vụ chính:** `users` *(tùy chọn giai đoạn sau)*, `courses`, `documents`, `document_pages`, `chunks`, `conversations`, `messages`, `learning_memory` *(tùy chọn giai đoạn sau)*, `quizzes`, `quiz_results`, `ingestion_metadata`.
2. **Vector Search (`pgvector`):** Lưu embedding của từng chunk ngay trong PostgreSQL; hỗ trợ lọc theo `course_id`, `document_id`, `page` kết hợp semantic similarity.
3. **Knowledge Graph Persistence:**
   - `graph_nodes`: `id`, `node_type`, `canonical_name`, `description`, `metadata`.
   - `graph_edges`: `id`, `source_node_id`, `target_node_id`, `relationship_type`, `evidence`, `confidence`, `source_document_id`, `source_page`.
   - *Lưu ý:* `NetworkX` chỉ dùng trong RAM khi cần chạy thuật toán duyệt đồ thị/tìm đường/subgraph.
4. **LangGraph Checkpoint:** Lưu trạng thái workflow bằng **PostgreSQL Checkpointer** (tách biệt hoàn toàn với bảng `conversations` và `messages`).

### C. Pipeline Nạp dữ liệu — Hybrid Local Ingestion (`Phase 1`)
```text
[PDF / DOCX / PPTX]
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
           [Image Processor & Filtering] (lọc bỏ logo, icon nhỏ, ảnh trùng lặp)
                  │
                  v
           [Local PaddleOCR] (cache kết quả theo hash ảnh)
                  │
                  v
           [Qwen2.5-7B Description] (nhận OCR text + cấu trúc -> tạo mô tả văn bản)
                  │
                  v
              Markdown
                  │
                  v
         [Chunking + Metadata]
                  │
                  v
            [PostgreSQL] (Transaction + Rollback)
             /        \
            v          v
       [pgvector]  [Graph Tables]
```

**Lưu ý xử lý ảnh/sơ đồ:**
- **Không** đưa ảnh trực tiếp vào `Qwen2.5-7B` bản text-only.
- Không mặc định OCR hiểu được toàn bộ mũi tên/kiến trúc sơ đồ phức tạp → luôn **lưu ảnh gốc + metadata** để người học xem lại khi cần.

### D. Incremental Ingestion Manifest
Mỗi tài liệu được quản lý phiên bản xử lý để tránh chạy lại thừa trên CPU:
```json
{
  "file_name": "Operating_System.pdf",
  "file_hash": "sha256_hash",
  "parser_version": "1.0",
  "chunking_version": "1.0",
  "embedding_model": "intfloat/multilingual-e5-small",
  "llm_model": "qwen2.5:7b",
  "status": "completed",
  "chunks_count": 125
}
```
- **Skip** nếu `file_hash` và các version pipeline không đổi.
- **Re-ingest** nếu file thay đổi; **Reprocess** tương ứng khi đổi parser/chunking; **Rebuild Vector Index** khi đổi embedding model; **Rebuild Graph** khi đổi LLM/prompt trích xuất.
- Toàn bộ thao tác ghi cập nhật vào PostgreSQL dùng **transaction + rollback** để đảm bảo đồng bộ.

### E. Knowledge Graph Schema
- **Node Types:** `Course`, `Lecture`, `Page/Slide`, `Concept`, `Algorithm`, `DataStructure`, `Example`.
- **Relationships:** `CONTAINS`, `EXPLAINS`, `REQUIRES`, `DEPENDS_ON`, `IMPLEMENTS`, `SOLVES`, `PREVENTS`, `CONTRASTS_WITH`, `RELATED_TO`.
- **Quy tắc chất lượng:** Chuẩn hóa `canonical_name` để tránh trùng lặp; mọi edge **bắt buộc có `evidence`, `confidence`, `source_document_id`, `source_page`**. Hỗ trợ liên kết `Concept` xuyên suốt nhiều môn học.

### F. Online Querying & LangGraph Workflow
```text
[User Query]
      │
      v
[Qwen2.5-7B Router]
      ├── Simple Definition ──────> [Vector Retrieval (pgvector)] ─────┐
      ├── Relationship / Multi-hop -> [Graph Retrieval (PostgreSQL)] ──┤
      └── Comparison / Complex ───> [Hybrid Retrieval (Vector + Graph)]┘
                                              │
                                              v
                                      [Context Fusion] (hợp nhất & loại trùng lặp)
                                              │
                                              v
                                    [Evidence Validation]
                                              │
                                              v
                                    [Qwen2.5-7B Generator]
                                              │
                                              v
                                     [Answer + Citations]
```
- **Các node dùng Qwen2.5-7B:** `Router`, `Graph Extractor`, `Grader`, `Rewrite`, `Generator`, `Summarizer`, `Quiz Generator`.
- **Các node thuần logic (không gọi LLM để tối ưu CPU):** `Vector Retrieval`, `Graph Retrieval`, `Context Fusion`, `Metadata Filtering`, `Evidence Validation` cơ bản, `Citation Formatting`.
- **Giới hạn vòng lặp:** `retry_count <= 2` để tránh gọi Qwen quá nhiều lần trên CPU.

---

## 4. Cấu trúc thư mục dự án

```text
cs-study-copilot/
├── app/
│   ├── core/
│   │   ├── config.py
│   │   └── dependencies.py
│   ├── database/
│   │   ├── connection.py
│   │   ├── session.py
│   │   ├── models/
│   │   ├── repositories/
│   │   └── migrations/
│   ├── llm/
│   │   ├── model.py
│   │   ├── prompts.py
│   │   └── structured_output.py
│   ├── ingestion/
│   │   ├── hash_store.py
│   │   ├── manifest.py
│   │   ├── parser.py
│   │   ├── vision_processor.py
│   │   ├── ocr_processor.py
│   │   ├── chunker.py
│   │   ├── vector_builder.py
│   │   └── graph_builder.py
│   ├── retrieval/
│   │   ├── vector_retriever.py
│   │   ├── graph_retriever.py
│   │   ├── hybrid_retriever.py
│   │   └── reranker.py
│   ├── nodes/
│   │   ├── router.py
│   │   ├── retriever.py
│   │   ├── grader.py
│   │   ├── rewrite.py
│   │   ├── generator.py
│   │   ├── evidence_validator.py
│   │   └── study_tasks.py
│   ├── memory/
│   │   ├── checkpoint.py
│   │   ├── conversation.py
│   │   └── learning_memory.py
│   └── evaluation/
│       ├── dataset.py
│       ├── retrieval_eval.py
│       └── rag_eval.py
├── data/
│   ├── raw/                  # Tài liệu gốc (PDF, DOCX, PPTX)
│   ├── parsed_md/            # Markdown sau khi parse
│   └── extracted_images/     # Ảnh gốc lưu kèm metadata để xem lại
├── tests/
├── alembic.ini
├── requirements.txt
└── README.md
```

---

## 5. Lộ trình triển khai (5 Phases)

> **Lưu ý chống over-engineering:** Ở Phase 1–2, chỉ dựng trước các bảng tối thiểu (`courses`, `documents`, `document_pages`, `chunks`, `ingestion_metadata`). Các phần mở rộng (`users`, `learning_memory`, `reranker`, UI/API) triển khai ở Phase sau khi lõi đã chạy mượt.

- [ ] **Phase 1 — Local Document Ingestion + PostgreSQL Setup & CPU Benchmark**
  - Benchmark `Qwen2.5-7B-Instruct` trên i3-1125G4 (`tokens/s`, RAM, chọn `num_ctx`).
  - Setup PostgreSQL + `pgvector` + SQLAlchemy + Alembic.
  - Xây dựng parser PDF/DOCX/PPTX, lọc ảnh + cache PaddleOCR + sinh mô tả bằng Qwen2.5-7B, quản lý SHA-256 manifest.
- [ ] **Phase 2 — PostgreSQL + `pgvector` Vector RAG**
  - Chunking + embedding local (`intfloat/multilingual-e5-small`).
  - Truy vấn semantic similarity có metadata filtering (`course`, `document`, `page`) và trả lời kèm citation.
- [ ] **Phase 3 — Knowledge Graph + GraphRAG**
  - Trích xuất Node/Edge bằng Qwen2.5-7B (Structured Output phẳng, có `evidence` & `confidence`).
  - Lưu vào `graph_nodes` / `graph_edges`, tích hợp `NetworkX` cho duyệt multi-hop và Hybrid Retrieval + Context Fusion.
- [ ] **Phase 4 — LangGraph Agent Workflow**
  - Xây dựng `StateGraph` với `Router`, `Retriever`, `Grader`, `Rewrite` (`retry_count <= 2`), `Evidence Validation`, `Generator`.
  - Tích hợp **PostgreSQL Checkpointer** cho trạng thái workflow.
- [ ] **Phase 5 — Memory, Study Features & Evaluation**
  - Triển khai `Conversation Memory`, `Summarizer`, `Quiz Generator` (và `Learning Memory` về sau).
  - Đánh giá trên bộ **50–100 câu hỏi thực tế** (Definition, Factual, Comparison, Multi-hop, Cross-course, Summary, Quiz, Unanswerable) với các chỉ số: `Recall@K`, `MRR`, `Faithfulness`, `Citation Accuracy`, `Latency`, `RAM/CPU Usage`, `Tokens/s`.