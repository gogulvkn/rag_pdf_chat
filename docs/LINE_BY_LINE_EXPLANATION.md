# app.py: Line-by-Line Explanation

This walks through `app.py` from top to bottom. Each block shows the original code with a plain-English comment on every line (`# ←` marks my explanation), followed by short notes on why it is written that way.

Python ideas used in this file, in one place:

| Idea | Meaning |
|---|---|
| `def f(x=5)` | A function with a default value for `x` |
| `yield` | Hands back one value and pauses. A function that uses `yield` is a **generator**. The UI uses this for streaming |
| `try / except` | Run code and catch an error instead of crashing |
| `[a for x in xs]` | List comprehension: build a list in one line |
| `{a for x in xs}` | Set comprehension: like a list but with duplicates removed |
| `lambda i: -scores[i]` | A tiny unnamed function, used here as a sort rule |
| `f"text {var}"` | f-string: inserts variables into text |
| `x[-100:]` | Slice: the last 100 items (or characters) |

---

## 1. Imports and the ZeroGPU stub

```python
import os                      # ← talk to the operating system: environment variables, file paths
from pathlib import Path       # ← modern way to handle file/folder paths
import re                      # ← regular expressions, used to split text
```

```python
try:                           # ← try this block; if it fails with ImportError, jump to except
    import spaces              # ← 'spaces' exists only on Hugging Face; it gives the @spaces.GPU decorator
except ImportError:            # ← we are NOT on Hugging Face (for example your PC)
    class _DummySpaces:        # ← make a fake 'spaces' object so the rest of the code still works
        @staticmethod          # ← a method that does not need an object instance
        def GPU(fn):           # ← imitates @spaces.GPU
            return fn          # ← returns the function unchanged (a decorator that does nothing)
    spaces = _DummySpaces()    # ← create the fake object under the name 'spaces'
```

```python
@spaces.GPU                    # ← decorator: marks the function below as "needs GPU" for ZeroGPU
def _gpu_stub():               # ← a function that exists only to satisfy ZeroGPU
    return None                # ← does nothing; it is never called, so it uses no GPU
```

**Why:** ZeroGPU Spaces crash at startup with `No @spaces.GPU function detected` unless one such function exists. Locally, the dummy class makes the decorator harmless.

```python
import chromadb                                    # ← the vector database
import gradio as gr                                # ← the web UI library (alias gr)
from openai import OpenAI                          # ← client used to talk to Groq (Groq copies OpenAI's API format)
from pypdf import PdfReader                        # ← reads PDF files
from sentence_transformers import CrossEncoder, SentenceTransformer   # ← the two models: reranker and embedder
```

---

## 2. Configuration

```python
BASE_DIR = Path(__file__).resolve().parent
```
- `__file__` is the path of `app.py` itself.
- `.resolve()` turns it into a full absolute path.
- `.parent` takes the folder that contains it. So `BASE_DIR` is the project folder, no matter where you start the app from.

```python
DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "db"))
```
- `os.getenv("DB_PATH", default)` reads an environment variable, and falls back to the default if it is not set.
- `BASE_DIR / "db"` joins paths (the `/` operator works on `Path` objects). `str(...)` converts it to plain text.
- Result: the database folder is `<project>/db` unless you override it.

```python
SAMPLE_PDF = os.getenv("SAMPLE_PDF", str(BASE_DIR / "data" / "sample.pdf"))
```
Same pattern: the demo PDF defaults to `<project>/data/sample.pdf`.

```python
BACKEND = os.getenv("BACKEND", "groq")  # "groq", "hf", or "ollama"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
```
These choose which LLM answers. Everything is overridable without editing code: `set BACKEND=ollama` on your PC, or a variable in the Space settings.

```python
os.makedirs(DB_PATH, exist_ok=True)
```
Creates the database folder. `exist_ok=True` means "do not error if it already exists".

---

## 3. Loading the models and the database

```python
#embedder = SentenceTransformer("all-MiniLM-L6-v2")
#reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
```
Commented-out old versions (the `#` makes Python ignore them). You can delete these two lines.

```python
embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
```
- Loads the **embedding model**, which turns text into a list of 384 numbers that capture its meaning. Similar meanings give similar numbers.
- `device="cpu"` forces it onto the CPU. On a ZeroGPU Space this avoids the fake-GPU environment that broke the app.

```python
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
```
Loads the **reranker**: it reads a question and a passage together and returns a relevance score. More accurate than embeddings, but slower, so it is used only on a shortlist.

```python
col = chromadb.PersistentClient(path=DB_PATH).get_or_create_collection(
    "docs_v2", metadata={"hnsw:space": "cosine"}
)
```
- `PersistentClient(path=DB_PATH)` opens a database stored on disk in `DB_PATH`.
- `get_or_create_collection("docs_v2", ...)` opens the collection named `docs_v2`, or creates it the first time. A collection is like a table.
- `{"hnsw:space": "cosine"}` tells Chroma to measure similarity by cosine distance (the angle between vectors), which suits text embeddings.
- `col` is now your handle for adding and searching chunks.

---

## 4. `chunk()`: splitting text into pieces

```python
def chunk(text, size=600, overlap=100):
```
Takes the text of one page. `size` is the maximum chunk length in characters; `overlap` is how many characters of the previous chunk are repeated at the start of the next one (so a sentence cut at a boundary is still understood).

```python
    cleaned = re.sub(r"[ \t]+", " ", text)
```
Replaces any run of spaces or tabs with a single space.

```python
    cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
```
Replaces two or more line breaks in a row with one, then `.strip()` removes whitespace at both ends. The comment above it in the file explains the goal: keep single line breaks so bullet lists and table rows stay readable.

```python
    if not cleaned:
        return []
```
If the page has no text (blank or scanned page), return an empty list and stop.

```python
    units = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
```
Splits the text into small units. The pattern means: split after a `.`, `!` or `?` that is followed by whitespace, **or** at any line break. So units are roughly sentences or lines.

```python
    chunks, current = [], ""
```
Two variables at once: `chunks` is the finished list, `current` is the chunk being built.

```python
    for u in units:
        u = u.strip()
        if not u:
            continue
```
Loop over every unit, trim it, and skip empty ones (`continue` jumps to the next unit).

```python
        sep = "\n" if current and (u.startswith("•") or u.startswith("-") or "|" in u) else " "
```
Decides what to put between the current text and the new unit:
- A newline if there is already text **and** the unit looks like a bullet (`•` or `-`) or a table row (contains `|`).
- Otherwise a space.

```python
        if len(current) + len(sep) + len(u) > size and current:
```
Would adding this unit make the chunk longer than `size`? (and `current` is not empty)

```python
            chunks.append(current.strip())
            current = (current[-overlap:] + sep + u).strip()
```
If yes: save the finished chunk, then start a new one made of the **last 100 characters** of the old chunk (`current[-overlap:]`), plus the separator, plus the new unit. That repeated tail is the overlap.

```python
        else:
            current = (current + sep + u).strip()
```
If it still fits, just append the unit to the current chunk.

```python
    if current.strip():
        chunks.append(current.strip())
    return chunks
```
After the loop, save whatever remains and return the list.

**Edge cases:** a single sentence longer than 600 characters becomes one oversized chunk. The overlap may begin mid-word.

---

## 5. `_resolve_file_path()`: handling uploaded files

```python
def _resolve_file_path(file_item):
```
The leading underscore means "internal helper". Gradio can hand over an uploaded file in different shapes depending on version; this function always returns a plain path string.

```python
    if isinstance(file_item, (str, os.PathLike)):
        return os.fspath(file_item)
```
If it is already a string or path-like object, convert to a string and return.

```python
    if isinstance(file_item, dict) and "path" in file_item:
        return file_item["path"]
```
If it is a dictionary with a `"path"` key, return that value.

```python
    if hasattr(file_item, "name") and file_item.name:
        return file_item.name
```
If it is an object with a `.name` attribute (older Gradio), use that.

```python
    raise ValueError(f"Unsupported uploaded file object: {type(file_item)}")
```
Otherwise raise an error that names the unexpected type, so you can see what happened.

---

## 6. `ingest()`: reading a PDF into the database

```python
def ingest(path):
    name = os.path.basename(path)
```
`basename` strips the folder: `C:\docs\guide.pdf` becomes `guide.pdf`. This name is shown in the UI and stored with every chunk.

```python
    ids, docs, metas = [], [], []
```
Three parallel lists that Chroma needs: unique IDs, chunk texts, and extra information (metadata) per chunk.

```python
    reader = PdfReader(path)
    for page_no, page in enumerate(reader.pages, start=1):
```
Open the PDF. `enumerate(..., start=1)` gives each page together with its number starting at 1 (instead of 0), so page numbers match what a person sees.

```python
        for i, c in enumerate(chunk(page.extract_text() or "")):
```
- `page.extract_text()` returns the page text, or `None` if there is none; `or ""` turns `None` into an empty string.
- `chunk(...)` splits it. `enumerate` numbers the chunks 0, 1, 2 within the page.

```python
            ids.append(f"{name}-p{page_no}-{i}")
            docs.append(c)
            metas.append({"source": name, "page": page_no})
```
For each chunk, record: an ID such as `guide.pdf-p2-3`, the text, and the metadata (file and page) used for filtering and citations.

```python
    if docs:
        col.upsert(
            ids=ids,
            documents=docs,
            embeddings=embedder.encode(docs).tolist(),
            metadatas=metas,
        )
```
- `if docs:` skip when nothing was extracted.
- `embedder.encode(docs)` turns all chunks into vectors in one batch; `.tolist()` converts the result into plain Python lists that Chroma accepts.
- `upsert` means update-or-insert: an existing ID is overwritten, a new one is added. Re-indexing the same file never creates duplicates.

```python
    print(f"[INGEST] {name}: {len(reader.pages)} pages -> {len(docs)} chunks (db={DB_PATH})")
    return len(docs)
```
Prints a log line (visible in the terminal or the Space's Logs tab) and returns the chunk count for the status box.

---

## 7. `indexed_sources()`: which files are in the database

```python
def indexed_sources():
    if col.count() == 0:
        return []
```
If the collection is empty, return an empty list.

```python
    return sorted({m["source"] for m in col.get(include=["metadatas"])["metadatas"]})
```
Read it inside-out:
1. `col.get(include=["metadatas"])` fetches the metadata of every chunk.
2. `["metadatas"]` picks that list out of the result.
3. `{m["source"] for m in ...}` is a **set comprehension**: take each chunk's `source` name, keeping each file once.
4. `sorted(...)` returns an alphabetical list.

---

## 8. Indexing the sample PDF at startup

```python
if col.count() == 0 and os.path.exists(SAMPLE_PDF):
```
Only when the database is empty **and** the sample file exists.

```python
    try:
        ingest(SAMPLE_PDF)
    except Exception as e:
        print(f"[INGEST ERROR] {SAMPLE_PDF}: {e}")
```
Index it, but if anything goes wrong, print the error instead of crashing the whole app.

---

## 9. `retrieve()`: finding the best passages

```python
def retrieve(question, sources, k=6, pool=15):
```
`sources` is the list of ticked file names; `k` is how many final passages to return; `pool` is the minimum number of candidates to fetch before reranking.

```python
    total_items = col.count()
    if total_items == 0 or not sources:
        print(f"[RETRIEVE] Empty collection or no sources selected: question={question!r} sources={sources}")
        return [], []
```
Guard clause: nothing to search, so return two empty lists. `{question!r}` prints the value with quotes, which makes spaces and odd characters visible in the log.

```python
    effective_pool = min(max(pool, 15 * len(sources)), total_items)
```
How many candidates to fetch:
- `15 * len(sources)`: 15 per selected document, so one document cannot crowd out the others.
- `max(pool, ...)`: at least 15.
- `min(..., total_items)`: never ask for more than the database holds.

```python
    res = col.query(
        query_embeddings=embedder.encode([question]).tolist(),
        n_results=effective_pool,
        where={"source": {"$in": sources}},
    )
```
**Stage 1, vector search.**
- The question is embedded the same way as the chunks (a list with one item, because the API accepts many queries).
- `n_results` is the candidate count.
- `where={"source": {"$in": sources}}` is a filter: only chunks whose `source` is in the ticked list.

```python
    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
```
Chroma returns a list of lists (one inner list per query). We sent one question, so `[0]` takes its results. The `if ... else []` protects against an empty answer.

```python
    if not docs:
        print(...)
        return [], []
```
Nothing matched, so return empties.

```python
    scores = reranker.predict([(question, d) for d in docs])
```
**Stage 2, reranking.** Build a (question, chunk) pair for every candidate and let the cross-encoder score each pair. Higher score means more relevant.

```python
    top_k = min(k, len(docs))
    order = sorted(range(len(docs)), key=lambda i: -scores[i])[:top_k]
```
- `top_k` guards against asking for more than we have.
- `range(len(docs))` is the positions 0, 1, 2 ...
- `sorted(..., key=lambda i: -scores[i])` sorts those positions by score. The minus sign flips the order so the **highest** score comes first.
- `[:top_k]` keeps only the best few positions.

```python
    print(f"\n[RETRIEVE] Q: {question} | sources={sources} | pool={effective_pool} -> top {top_k}")
    for rank, idx in enumerate(order, start=1):
        preview = docs[idx].replace("\n", " ")[:120]
        print(f"  #{rank} score={scores[idx]:.4f} [{metas[idx]['source']} p.{metas[idx]['page']}] {preview}...")
```
Debug output: for each kept chunk, print its rank, score (4 decimals), file, page and the first 120 characters. When an answer looks wrong, this log shows whether the right passage was found.

```python
    return [docs[i] for i in order], [metas[i] for i in order]
```
Return the chosen chunk texts and their metadata, in best-first order.

---

## 10. `build_prompt()`: the text sent to the LLM

```python
def build_prompt(question, docs):
    context = "\n\n---\n\n".join(docs)
```
Join all chunks into one block, separated by a blank line, `---`, and another blank line.

```python
    return f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question: {question}
Answer:"""
```
A triple-quoted f-string. The two rules at the top are what make the app answer from your documents only and admit when it does not know. `{context}` and `{question}` are filled in.

---

## 11. `stream_answer()`: calling the LLM and streaming the reply

```python
def stream_answer(question, docs):
    messages = [{"role": "user", "content": build_prompt(question, docs)}]
```
Chat APIs take a list of messages. We send one message with the role `user`.

### Groq branch

```python
    if BACKEND == "groq":
        client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=os.environ["GROQ_API_KEY"],
        )
```
Groq accepts the same request format as OpenAI, so the OpenAI library is reused by pointing `base_url` at Groq. `os.environ["GROQ_API_KEY"]` reads the secret and **raises an error if it is missing** (caught later in `respond`).

```python
        stream = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=800,
            stream=True,
        )
```
- `temperature=0.2`: low randomness, so answers stay faithful to the context.
- `max_tokens=800`: upper limit on reply length. gpt-oss models use part of this budget for hidden reasoning, so it is kept generous.
- `stream=True`: the answer arrives piece by piece.

```python
        for part in stream:
            if part.choices and part.choices[0].delta.content:
                yield part.choices[0].delta.content
```
Loop over incoming pieces. Some pieces have no text (for example the final one), so check first. `yield` hands each text piece to whoever called this function and then pauses, which is what creates the live typing effect.

### Hugging Face branch

```python
    elif BACKEND == "hf":
        from huggingface_hub import InferenceClient
        client = InferenceClient(api_key=os.environ["HF_TOKEN"])
        ...
```
Same idea with the Hugging Face client. The import is inside the branch so the package is only needed if you use this backend.

### Ollama branch

```python
    else:  # ollama (local only)
        import ollama
        for part in ollama.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            stream=True,
            options={"num_ctx": 4096, "temperature": 0.2, "num_predict": 300},
            keep_alive="30m",
        ):
            yield part["message"]["content"]
```
- `num_ctx`: how much text the model can read at once (the prompt must fit).
- `num_predict`: maximum new tokens.
- `keep_alive="30m"`: keep the model in memory for 30 minutes so the next question does not wait for a reload.

---

## 12. `format_sources()`

```python
def format_sources(docs, metas):
    out = []
    for d, m in zip(docs, metas):
```
`zip` walks two lists together: each chunk with its metadata.

```python
        snippet = d[:400] + ("..." if len(d) > 400 else "")
```
Take the first 400 characters, and add `...` if the chunk was longer.

```python
        out.append(f"**{m['source']}** · page {m['page']}\n\n> {snippet}")
    return "\n\n---\n\n".join(out)
```
Build Markdown: bold file name, page number, then the snippet as a quote (`>`). Join the entries with a divider line.

---

## 13. `index_files()`: the Index button

```python
def index_files(files):
    if not files:
        return "Upload at least one PDF.", gr.update()
```
If nothing was uploaded, show a hint. `gr.update()` with no arguments means "leave the checkbox list as it is". The function returns two values because the button has two outputs.

```python
    msgs = []
    for f in files:
        try:
            path = _resolve_file_path(f)
            count = ingest(path)
            msgs.append(f"{os.path.basename(path)}: {count} chunks")
        except Exception as e:
            msgs.append(f"Error indexing file: {e}")
```
For each uploaded file: find its path, index it, and record `name: N chunks`. The `try/except` is **per file**, so one broken PDF does not stop the others.

```python
    srcs = indexed_sources()
    return "\n".join(msgs), gr.update(choices=srcs, value=srcs)
```
Re-read the file list from the database, then return (1) the status text and (2) an update for the checkboxes: `choices` is the list of options and `value=srcs` ticks all of them.

---

## 14. `respond()`: answering a question

```python
def respond(message, history, selected):
```
- `message`: the text the user typed.
- `history`: the chat so far (a list of `{"role": ..., "content": ...}` dictionaries).
- `selected`: the ticked file names.

```python
    history = history + [{"role": "user", "content": message}]
```
Add the user's message to the chat. `history + [...]` makes a new list instead of changing the old one.

```python
    if col.count() == 0 or not selected:
        history.append({"role": "assistant", "content": "Upload and index a PDF first."})
        yield history, "", ""
        return
```
If there is nothing to search, show a help message. `yield` sends three values to the three outputs (chat, textbox, sources panel); `""` clears the textbox. `return` ends the function.

```python
    k = 4 if BACKEND == "ollama" else 6
```
A conditional expression: use 4 passages with the small local model (less text for it to read), 6 otherwise.

```python
    docs, metas = retrieve(message, selected, k=k)
    sources_md = format_sources(docs, metas)
```
Find the best passages and prepare the Markdown for the Sources panel.

```python
    history.append({"role": "assistant", "content": ""})
    answer = ""
```
Add an empty assistant message that will be filled in as text arrives, and start an empty answer string.

```python
    try:
        for tok in stream_answer(message, docs):
            answer += tok
            history[-1]["content"] = answer
            yield history, "", sources_md
```
For every text piece from the LLM: append it to `answer`, write the growing answer into the last chat message (`history[-1]`), and `yield` again so Gradio redraws the screen. Many small yields make the answer appear to type itself.

```python
    except Exception as e:
        history[-1]["content"] = f"LLM error: {e}"
        yield history, "", sources_md
```
If anything fails (missing key, wrong model name, rate limit), show the error text in the chat instead of crashing.

---

## 15. The UI

```python
with gr.Blocks(title="Chat with your PDFs") as demo:
```
Creates the page. `with` means everything indented below is placed inside it.

```python
    gr.Markdown("# 📄 Chat with your PDFs\n" "Reranked RAG ... *Uploaded PDFs are processed ...*")
```
A heading plus a privacy note, written in Markdown. Adjacent strings in Python are joined into one.

```python
    with gr.Row():
        with gr.Column(scale=1):
```
A row split into two columns. `scale=1` versus `scale=3` makes the left column a quarter of the width and the right three quarters.

Left column:

```python
            files = gr.File(label="Upload PDFs", file_count="multiple", file_types=[".pdf"])
```
An upload box that accepts several `.pdf` files.

```python
            index_btn = gr.Button("Index")
            status = gr.Textbox(label="Status", interactive=False, lines=3)
```
The Index button, and a read-only (`interactive=False`) box that shows results.

```python
            srcs = indexed_sources()
            selected = gr.CheckboxGroup(choices=srcs, value=srcs, label="Search in")
```
Reads the indexed files at startup and shows them as checkboxes, all ticked.

```python
            gr.Markdown(f"Backend: `{BACKEND}` · DB: `{DB_PATH}`")
```
Shows which backend and database folder are active, which is handy for debugging.

Right column:

```python
            try:
                chat = gr.Chatbot(type="messages", height=480)  # Gradio 5.x
            except TypeError:
                chat = gr.Chatbot(height=480)  # Gradio 6.x (messages is default)
```
Gradio 5 needs `type="messages"`, while Gradio 6 removed that argument and raises `TypeError`. The code tries one and falls back to the other, so it works on both.

```python
            box = gr.Textbox(placeholder="Ask a question about your documents", show_label=False)
            with gr.Accordion("Sources", open=False):
                sources_view = gr.Markdown()
```
The question box, and a collapsed panel that shows the sources.

Wiring (outside the `with` blocks, but still inside `Blocks`):

```python
    index_btn.click(index_files, files, [status, selected])
```
When the Index button is clicked: call `index_files`, give it the uploaded `files`, and send its two return values to `status` and `selected`.

```python
    box.submit(respond, [box, chat, selected], [chat, box, sources_view])
```
When the user presses Enter in the box: call `respond` with the textbox text, the chat history and the ticked files, and send each yielded triple to the chat, the textbox (cleared) and the Sources panel.

```python
demo.queue().launch(ssr_mode=False)
```
- `queue()` is required for streaming (generator) functions.
- `launch()` starts the web server (port 7860).
- `ssr_mode=False` turns off experimental server-side rendering, which was stopping the Space process at startup.

---

## 16. The whole flow in one picture

```
Startup:  load models ─► open Chroma ─► index data/sample.pdf (if the database is empty)

Index:    upload ─► index_files ─► ingest ─► chunk ─► embed ─► upsert ─► refresh checkboxes

Question: Enter ─► respond ─► retrieve (vector search ─► rerank) ─► stream_answer ─► tokens ─► chat
                                 └─► format_sources ─► Sources panel
```

If you remember only one thing: **chunk → embed → store**, then **search → rerank → prompt → stream**.
