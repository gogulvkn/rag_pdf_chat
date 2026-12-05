import os
from pathlib import Path
import re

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


import chromadb
import gradio as gr
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import CrossEncoder, SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = os.getenv("DB_PATH", str(BASE_DIR / "db"))
SAMPLE_PDF = os.getenv("SAMPLE_PDF", str(BASE_DIR / "data" / "sample.pdf"))

BACKEND = os.getenv("BACKEND", "groq")  # "groq", "hf", or "ollama"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

os.makedirs(DB_PATH, exist_ok=True)

#embedder = SentenceTransformer("all-MiniLM-L6-v2")
#reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

col = chromadb.PersistentClient(path=DB_PATH).get_or_create_collection(
    "docs_v2", metadata={"hnsw:space": "cosine"}
)


# ---------- Indexing ----------
def chunk(text, size=600, overlap=100):
    # Preserve line breaks so list items and table rows stay readable
    cleaned = re.sub(r"[ \t]+", " ", text)
    cleaned = re.sub(r"\n{2,}", "\n", cleaned).strip()
    if not cleaned:
        return []

    units = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    chunks, current = [], ""
    for u in units:
        u = u.strip()
        if not u:
            continue
        sep = "\n" if current and (u.startswith("•") or u.startswith("-") or "|" in u) else " "
        if len(current) + len(sep) + len(u) > size and current:
            chunks.append(current.strip())
            current = (current[-overlap:] + sep + u).strip()
        else:
            current = (current + sep + u).strip()
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _resolve_file_path(file_item):
    if isinstance(file_item, (str, os.PathLike)):
        return os.fspath(file_item)
    if isinstance(file_item, dict) and "path" in file_item:
        return file_item["path"]
    if hasattr(file_item, "name") and file_item.name:
        return file_item.name
    raise ValueError(f"Unsupported uploaded file object: {type(file_item)}")


def ingest(path):
    name = os.path.basename(path)
    ids, docs, metas = [], [], []
    reader = PdfReader(path)
    for page_no, page in enumerate(reader.pages, start=1):
        for i, c in enumerate(chunk(page.extract_text() or "")):
            ids.append(f"{name}-p{page_no}-{i}")
            docs.append(c)
            metas.append({"source": name, "page": page_no})
    if docs:
        col.upsert(
            ids=ids,
            documents=docs,
            embeddings=embedder.encode(docs).tolist(),
            metadatas=metas,
        )
    print(f"[INGEST] {name}: {len(reader.pages)} pages -> {len(docs)} chunks (db={DB_PATH})")
    return len(docs)


def indexed_sources():
    if col.count() == 0:
        return []
    return sorted({m["source"] for m in col.get(include=["metadatas"])["metadatas"]})


if col.count() == 0 and os.path.exists(SAMPLE_PDF):
    try:
        ingest(SAMPLE_PDF)
    except Exception as e:
        print(f"[INGEST ERROR] {SAMPLE_PDF}: {e}")


# ---------- Retrieval ----------
def retrieve(question, sources, k=6, pool=15):
    total_items = col.count()
    if total_items == 0 or not sources:
        print(f"[RETRIEVE] Empty collection or no sources selected: question={question!r} sources={sources}")
        return [], []

    effective_pool = min(max(pool, 15 * len(sources)), total_items)
    res = col.query(
        query_embeddings=embedder.encode([question]).tolist(),
        n_results=effective_pool,
        where={"source": {"$in": sources}},
    )
    docs = res["documents"][0] if res["documents"] else []
    metas = res["metadatas"][0] if res["metadatas"] else []
    if not docs:
        print(f"[RETRIEVE] No docs found for question={question!r} sources={sources}")
        return [], []

    scores = reranker.predict([(question, d) for d in docs])
    top_k = min(k, len(docs))
    order = sorted(range(len(docs)), key=lambda i: -scores[i])[:top_k]

    print(f"\n[RETRIEVE] Q: {question} | sources={sources} | pool={effective_pool} -> top {top_k}")
    for rank, idx in enumerate(order, start=1):
        preview = docs[idx].replace("\n", " ")[:120]
        print(f"  #{rank} score={scores[idx]:.4f} [{metas[idx]['source']} p.{metas[idx]['page']}] {preview}...")

    return [docs[i] for i in order], [metas[i] for i in order]


# ---------- Generation ----------
def build_prompt(question, docs):
    context = "\n\n---\n\n".join(docs)
    return f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the document."

Context:
{context}

Question: {question}
Answer:"""


def stream_answer(question, docs):
    messages = [{"role": "user", "content": build_prompt(question, docs)}]

    if BACKEND == "groq":
        client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=os.environ["GROQ_API_KEY"],
        )
        stream = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=800,
            stream=True,
        )
        for part in stream:
            if part.choices and part.choices[0].delta.content:
                yield part.choices[0].delta.content

    elif BACKEND == "hf":
        from huggingface_hub import InferenceClient

        client = InferenceClient(api_key=os.environ["HF_TOKEN"])
        stream = client.chat.completions.create(
            model=HF_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=400,
            stream=True,
        )
        for part in stream:
            if part.choices and part.choices[0].delta.content:
                yield part.choices[0].delta.content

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


def format_sources(docs, metas):
    out = []
    for d, m in zip(docs, metas):
        snippet = d[:400] + ("..." if len(d) > 400 else "")
        out.append(f"**{m['source']}** · page {m['page']}\n\n> {snippet}")
    return "\n\n---\n\n".join(out)


# ---------- UI callbacks ----------
def index_files(files):
    if not files:
        return "Upload at least one PDF.", gr.update()
    msgs = []
    for f in files:
        try:
            path = _resolve_file_path(f)
            count = ingest(path)
            msgs.append(f"{os.path.basename(path)}: {count} chunks")
        except Exception as e:
            msgs.append(f"Error indexing file: {e}")
    srcs = indexed_sources()
    return "\n".join(msgs), gr.update(choices=srcs, value=srcs)


def respond(message, history, selected):
    history = history + [{"role": "user", "content": message}]
    if col.count() == 0 or not selected:
        history.append({"role": "assistant", "content": "Upload and index a PDF first."})
        yield history, "", ""
        return

    k = 4 if BACKEND == "ollama" else 6
    docs, metas = retrieve(message, selected, k=k)
    sources_md = format_sources(docs, metas)
    history.append({"role": "assistant", "content": ""})
    answer = ""
    try:
        for tok in stream_answer(message, docs):
            answer += tok
            history[-1]["content"] = answer
            yield history, "", sources_md
    except Exception as e:
        history[-1]["content"] = f"LLM error: {e}"
        yield history, "", sources_md


# ---------- UI ----------
with gr.Blocks(title="Chat with your PDFs") as demo:
    gr.Markdown(
        "# 📄 Chat with your PDFs\n"
        "Reranked RAG with page citations. "
        "*Uploaded PDFs are processed by a third-party LLM API. Don't upload sensitive documents.*"
    )
    with gr.Row():
        with gr.Column(scale=1):
            files = gr.File(label="Upload PDFs", file_count="multiple", file_types=[".pdf"])
            index_btn = gr.Button("Index")
            status = gr.Textbox(label="Status", interactive=False, lines=3)
            srcs = indexed_sources()
            selected = gr.CheckboxGroup(choices=srcs, value=srcs, label="Search in")
            gr.Markdown(f"Backend: `{BACKEND}` · DB: `{DB_PATH}`")
        with gr.Column(scale=3):
            try:
                chat = gr.Chatbot(type="messages", height=480)  # Gradio 5.x
            except TypeError:
                chat = gr.Chatbot(height=480)  # Gradio 6.x (messages is default)

            box = gr.Textbox(placeholder="Ask a question about your documents", show_label=False)
            with gr.Accordion("Sources", open=False):
                sources_view = gr.Markdown()

    index_btn.click(index_files, files, [status, selected])
    box.submit(respond, [box, chat, selected], [chat, box, sources_view])

demo.queue().launch(ssr_mode=False)