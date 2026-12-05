# RAG PDF Chat: Code Documentation

Technical reference for `app.py` and the evaluation scripts. For setup, deployment and results, see `README.md`.

Repository: https://github.com/gogulvkn/rag_pdf_chat
Live demo: https://huggingface.co/spaces/gogulvkn/rag_pdf_chat

---

## 1. Overview

The whole application is one file, `app.py`, organized in six sections:

| Section | Responsibility |
|---|---|
| Startup and config | Environment variables, ZeroGPU stub, model loading, database connection |
| Indexing | `chunk`, `_resolve_file_path`, `ingest`, `indexed_sources` |
| Retrieval | `retrieve` (vector search, then rerank) |
| Generation | `build_prompt`, `stream_answer` (three LLM backends) |
| UI callbacks | `format_sources`, `index_files`, `respond` |
| UI layout | Gradio `Blocks` definition and event wiring |

### Request lifecycle

```
Index click:  files ─► index_files ─► ingest ─► chunk ─► embed ─► Chroma.upsert
                                                         └─► CheckboxGroup refreshed

Question:     textbox ─► respond ─► retrieve ─► Chroma.query (filtered by source)
                                       └─► CrossEncoder.predict ─► top-k chunks
                                  ─► stream_answer ─► build_prompt ─► LLM stream
                                  ─► yields (chat history, cleared textbox, sources markdown)
```

---

## 2. Data model

One ChromaDB collection named `docs_v2` (cosine distance). Each stored item:

| Field | Value | Example |
|---|---|---|
| `id` | `<file name>-p<page>-<chunk index>` | `guide.pdf-p2-3` |
| `document` | chunk text (about 600 characters) | `"Listen carefully. Give the other person..."` |
| `embedding` | 384-dimension float vector from `all-MiniLM-L6-v2` | |
| `metadata` | `{"source": <file name>, "page": <1-based page>}` | `{"source": "guide.pdf", "page": 2}` |

Consequences of this design:

- IDs are deterministic, so re-indexing the same file **overwrites** its chunks (`upsert`) instead of duplicating them.
- Two different files with the **same file name** collide and overwrite each other.
- Filtering by document uses the `source` metadata field.

---

## 3. Startup and configuration

### ZeroGPU stub

```python
try:
    import spaces
except ImportError:
    class _DummySpaces:
        @staticmethod
        def GPU(fn):
            return fn
    spaces = _DummySpaces()

@spaces.GPU
def _gpu_stub():
    return None
```

Hugging Face ZeroGPU Spaces refuse to start unless the code contains at least one `@spaces.GPU` function. The `spaces` package exists only on Hugging Face, so locally the `ImportError` branch supplies a dummy decorator that returns the function unchanged. `_gpu_stub` is never called and uses no GPU quota.

### Environment variables

| Variable | Default | Used by |
|---|---|---|
| `DB_PATH` | `<app folder>/db` | ChromaDB storage folder |
| `SAMPLE_PDF` | `<app folder>/data/sample.pdf` | Document indexed on first start |
| `BACKEND` | `groq` | `stream_answer` (`groq`, `hf`, or `ollama`) |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq backend |
| `HF_MODEL` | `meta-llama/Llama-3.1-8B-Instruct` | Hugging Face backend |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Ollama backend |
| `GROQ_API_KEY` | required for `groq` | read inside `stream_answer` |
| `HF_TOKEN` | required for `hf` | read inside `stream_answer` |

API keys are read at request time with `os.environ[...]`, so a missing key raises `KeyError`, which `respond` catches and shows as `LLM error: ...`.

### Models and database

```python
embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
col = chromadb.PersistentClient(path=DB_PATH).get_or_create_collection(
    "docs_v2", metadata={"hnsw:space": "cosine"}
)
```

- Both models load once at import time and are shared by all requests.
- On ZeroGPU hardware, pass `device="cpu"` to both constructors (`SentenceTransformer("all-MiniLM-L6-v2", device="cpu")` and `CrossEncoder(..., device="cpu")`). The app has no GPU work, and this avoids the emulated-GPU environment.
- Changing the embedding model requires a **new collection name** (or deleting `db/`), because vectors from different models are not comparable.

### Sample document

```python
if col.count() == 0 and os.path.exists(SAMPLE_PDF):
    ingest(SAMPLE_PDF)
```

Runs once at startup when the database is empty, so the demo has something to search immediately. Wrapped in `try/except` so a bad sample file does not crash the app.

---

## 4. Indexing

### `chunk(text, size=600, overlap=100) -> list[str]`

Splits one page of text into overlapping chunks.

Steps:
1. Collapse runs of spaces and tabs into one space, collapse repeated newlines into one, and strip. Returns `[]` for empty text.
2. Split into units on sentence endings (`. ! ?`) or newlines.
3. Append units to the current chunk. The separator is a newline when the unit looks like a bullet (`•`, `-`) or table row (contains `|`), otherwise a space. This keeps list items and table rows readable.
4. When adding a unit would exceed `size`, save the current chunk and start a new one that begins with the **last `overlap` characters** of the previous chunk.
5. Save the final chunk.

Behaviors to know:
- A single unit longer than `size` becomes one oversized chunk (there is no hard split).
- The overlap is taken by character count, so it can start mid-word. This is harmless for embeddings but visible in the Sources panel.
- Chunks never cross page boundaries, because `ingest` calls `chunk` once per page.

### `_resolve_file_path(file_item) -> str`

Gradio returns uploaded files in different shapes depending on version. This helper normalizes them:

| Input | Handling |
|---|---|
| `str` or `PathLike` | used as is |
| `dict` with `"path"` | returns `file_item["path"]` |
| object with `.name` | returns `.name` |
| anything else | raises `ValueError` |

### `ingest(path) -> int`

Reads a PDF, chunks it page by page, embeds the chunks, and writes them to ChromaDB. Returns the number of chunks stored.

1. `name = os.path.basename(path)` becomes the `source` shown in the UI.
2. For each page (1-based), run `chunk(page.extract_text() or "")`. Pages without extractable text contribute nothing.
3. Build parallel lists `ids`, `docs`, `metas`.
4. If any chunks exist, call `col.upsert(...)` with embeddings from `embedder.encode(docs).tolist()` (batched in one call).
5. Print a log line `[INGEST] <name>: <pages> pages -> <chunks> chunks`.

Gotchas:
- A scanned PDF returns 0 chunks (no OCR).
- Re-indexing an edited file with the same name overwrites matching IDs but does **not** delete stale chunks if the new version has fewer. Delete `db/` to start clean.

### `indexed_sources() -> list[str]`

Returns a sorted list of unique `source` names currently in the collection. It loads all metadata, which is fine for demo-sized collections but scales linearly with chunk count.

---

## 5. Retrieval

### `retrieve(question, sources, k=6, pool=15) -> (docs, metas)`

Two-stage retrieval restricted to the selected documents.

```python
effective_pool = min(max(pool, 15 * len(sources)), total_items)
res = col.query(
    query_embeddings=embedder.encode([question]).tolist(),
    n_results=effective_pool,
    where={"source": {"$in": sources}},
)
scores = reranker.predict([(question, d) for d in docs])
order = sorted(range(len(docs)), key=lambda i: -scores[i])[:top_k]
```

| Step | Detail |
|---|---|
| Guard | Returns `([], [])` if the collection is empty or no document is selected |
| Pool size | At least 15, growing by 15 per selected document, capped at the collection size, so every selected file can contribute candidates |
| Stage 1 | Vector search (cosine) with a metadata filter on `source` |
| Stage 2 | The cross-encoder scores each (question, chunk) pair; highest scores win |
| Output | The top `k` chunks and their metadata, in rank order |
| Logging | Prints each retained chunk with score, file, page and a 120-character preview |

The log lines are the fastest way to debug a bad answer: they show whether the right passage was retrieved before the LLM saw anything.

---

## 6. Generation

### `build_prompt(question, docs) -> str`

```
Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the document."

Context:
<chunk 1>

---

<chunk 2> ...

Question: <question>
Answer:
```

The "only the context" rule plus a fixed refusal sentence reduces hallucination and makes out-of-scope questions easy to test.

Possible improvement: prefix each chunk with `[file, page N]`. With several documents the model can then name which file an answer came from.

### `stream_answer(question, docs)` (generator)

Yields text pieces as the LLM produces them. The backend is chosen by `BACKEND`:

| Backend | Client | Notes |
|---|---|---|
| `groq` | `openai.OpenAI(base_url="https://api.groq.com/openai/v1")` | `temperature=0.2`, `max_tokens=800`. gpt-oss models spend part of the budget on hidden reasoning, hence the larger limit |
| `hf` | `huggingface_hub.InferenceClient` | Needs Inference Providers credits; `max_tokens=400` |
| `ollama` (anything else) | `ollama.chat(stream=True)` | `num_ctx=4096`, `num_predict=300`, `keep_alive="30m"` keeps the model loaded between questions |

Each branch yields only non-empty `delta.content` pieces. The `hf` and `ollama` imports are inside their branches, so those packages are optional unless the backend is used.

### Adding a new backend

Add one more branch inside `stream_answer`:

```python
elif BACKEND == "mybackend":
    client = ...                         # create client
    for part in client.stream(messages): # call the API with stream=True
        yield part.text                  # yield plain text pieces only
```

No other function changes, because the rest of the app consumes a plain string generator.

---

## 7. UI callbacks

### `format_sources(docs, metas) -> str`

Builds the Markdown shown in the **Sources** accordion: bold `file · page N`, then a quoted snippet of up to 400 characters, with `---` between entries.

### `index_files(files) -> (status_text, gr.update)`

Bound to the **Index** button.

1. Returns a hint message when nothing is uploaded.
2. For each file: resolve the path, call `ingest`, and append `"<name>: <n> chunks"` to the status. Each file has its own `try/except`, so one bad PDF does not stop the others.
3. Refreshes the **Search in** checkboxes with `gr.update(choices=srcs, value=srcs)`, which selects every indexed document by default.

### `respond(message, history, selected)` (generator)

Bound to textbox submit. Each `yield` returns three values for the outputs `[chat, box, sources_view]`.

1. Append the user message to `history` (a list of `{"role", "content"}` dicts).
2. If the collection is empty or no file is selected, answer `"Upload and index a PDF first."` and stop.
3. Retrieve with `k=4` for Ollama (small context) or `k=6` otherwise.
4. Append an empty assistant message, then, for every streamed token, grow its `content` and yield the updated history together with the Sources markdown. This produces the typing effect.
5. Any exception from the LLM call becomes `LLM error: <message>` in the chat instead of crashing the app.

Yielding `""` as the second value clears the textbox after each question.

---

## 8. UI layout

```
gr.Blocks
└── Row
    ├── Column (scale 1)  : File uploader · Index button · Status box · "Search in" checkboxes · backend info
    └── Column (scale 3)  : Chatbot · question textbox · Sources accordion
```

Wiring:

```python
index_btn.click(index_files, files, [status, selected])
box.submit(respond, [box, chat, selected], [chat, box, sources_view])
demo.queue().launch(ssr_mode=False)
```

- `demo.queue()` is required for generator (streaming) callbacks.
- `ssr_mode=False` disables Gradio's experimental server-side rendering, which stopped the Space process at startup.
- The chatbot is created in a `try/except TypeError`: Gradio 5 needs `type="messages"`, while Gradio 6 removed that argument and uses messages format by default. The same file runs on both.

---

## 9. Evaluation scripts

Both scripts open the same ChromaDB collection (`docs_v2`) that the app writes, so **run them from the project root** and index your PDFs first.

### `eval/make_eval.py`

Generates test questions automatically.

1. Loads all chunks longer than 300 characters and shuffles them with a fixed seed (42) for repeatability.
2. For each chunk, asks the Groq model for JSON: `{"question": ..., "keyword": ...}`, where the keyword is a short phrase copied from the chunk.
3. Keeps an item only if the keyword really appears in the chunk, which guarantees a verifiable answer.
4. Stops at `N = 15` items and writes `eval/eval_set.json`.

### `eval/eval.py`

Measures retrieval quality with and without the reranker.

| Function | Purpose |
|---|---|
| `norm(t)` | Lowercases and collapses whitespace so keyword matching is not thrown off by line breaks |
| `candidates(q)` | Vector search for `POOL = 15` chunks |
| `rerank(q, docs)` | Reorders those chunks by cross-encoder score |
| `first_hit_rank(docs, kw)` | Position (1-based) of the first chunk containing the keyword, or `None` |
| `run()` | Prints Hit@1/3/5 and MRR for `baseline` and `reranked`, then lists questions missed even in the top 15 |

Metric definitions:
- **Hit@k** = questions with a correct chunk in the top k, divided by total questions.
- **MRR** = average of `1 / rank` of the first correct chunk (0 when missing).

Limitation: the eval searches all indexed documents without a source filter, and it measures retrieval only, not the quality of the final answer.

---

## 10. Design decisions

| Decision | Reason | Trade-off |
|---|---|---|
| No LangChain / LlamaIndex | Every step stays visible and debuggable | More code to maintain |
| Chunk by page | Enables exact page citations | Passages that span a page break are split |
| Cross-encoder reranking | Large precision gain for a small latency cost | Extra model to download and run |
| Retrieval pool grows with document count | Stops one document crowding out the others | Slightly slower with many documents |
| `upsert` with deterministic IDs | Safe to re-index | Stale chunks remain if a file shrinks |
| Backend chosen by environment variable | Same code runs locally, offline, and hosted | Only the three backends are wired in |
| Generators for LLM output | Streaming UI with no extra libraries | Callbacks must be generators |

---

## 11. Known limitations (code level)

- **One global index.** All visitors share the same collection. Per-session isolation would need a collection per session ID, for example `get_or_create_collection(f"docs_{session_id}")` created lazily and deleted after a timeout.
- **No OCR.** Pages with no text layer are silently skipped.
- **No chunk labels in the prompt.** The model cannot tell which file a passage came from, which weakens answers that compare documents.
- **No query rewriting.** Follow-up questions are retrieved verbatim.
- **File-name collisions.** Same-named uploads overwrite each other.
- **API-key errors surface at question time**, not at startup.

---

## 12. Manual test checklist

Run after any change to `app.py`.

1. App starts and the sample document appears under **Search in**.
2. Upload two PDFs with different names, click **Index**, and check that both show chunk counts and both appear as checkboxes.
3. Ask a question only document A answers. **Sources** must show document A.
4. Ask a question only document B answers. **Sources** must show document B.
5. Untick document A and repeat step 3. The answer must say it does not know.
6. Ask something unrelated to every document. Expect `I don't know based on the document.`
7. Upload a scanned PDF. Expect `0 chunks` in the status and no crash.
8. Remove the API key and ask a question. Expect a readable `LLM error` in the chat.
9. Check the terminal or Space logs for `[INGEST]` and `[RETRIEVE]` lines.
10. Run `python eval/eval.py` and compare the table with the previous run.

---

## 13. Extension recipes

**Change chunk size or overlap.** Edit the defaults of `chunk(...)`, delete `db/`, and re-index (old chunks keep their old size otherwise). Re-run the eval and compare.

**Retrieve more or fewer passages.** Change `k` in `respond` (`4` for Ollama, `6` otherwise). More passages improve recall but lengthen the prompt and slow generation.

**Label passages in the prompt.** In `stream_answer`, pass `metas` through to `build_prompt`, and build the context as:
```python
context = "\n\n---\n\n".join(
    f"[{m['source']}, page {m['page']}]\n{d}" for d, m in zip(docs, metas)
)
```
Update the call in `respond` to `stream_answer(message, docs, metas)`.

**Swap the embedding model.** Change the model name, give the collection a new name (for example `docs_v3`), and re-index. Update `eval/` to use the same model and collection.

**Add hybrid search.** Build a BM25 index over the same chunks (for example with `rank_bm25`), merge its top results with the vector results (reciprocal rank fusion), and rerank the merged list.
