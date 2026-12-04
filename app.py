import os
import re

import spaces

@spaces.GPU
def _gpu_stub():
    return None

import chromadb
import gradio as gr
from openai import OpenAI
from pypdf import PdfReader
from sentence_transformers import CrossEncoder, SentenceTransformer


BACKEND = os.getenv("BACKEND", "groq")          # "groq", "hf" or "ollama"
OLLAMA_MODEL = "qwen2.5:1.5b"
HF_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
GROQ_MODEL = "openai/gpt-oss-20b"
SAMPLE_PDF = "data/sample.pdf"

embedder = SentenceTransformer("all-MiniLM-L6-v2")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
col = chromadb.PersistentClient(path="./db").get_or_create_collection(
    "docs_v2", metadata={"hnsw:space": "cosine"}
)


# ---------- Indexing ----------
def chunk(text, size=800, overlap=100):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) > size and current:
            chunks.append(current.strip())
            current = current[-overlap:] + " " + s
        else:
            current += " " + s
    if current.strip():
        chunks.append(current.strip())
    return chunks


def ingest(path):
    name = os.path.basename(path)
    ids, docs, metas = [], [], []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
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
    return len(docs)


def indexed_sources():
    if col.count() == 0:
        return []
    return sorted({m["source"] for m in col.get(include=["metadatas"])["metadatas"]})


if col.count() == 0 and os.path.exists(SAMPLE_PDF):
    ingest(SAMPLE_PDF)


# ---------- Retrieval ----------
def retrieve(question, sources, k=5, pool=15):
    res = col.query(
        query_embeddings=embedder.encode([question]).tolist(),
        n_results=pool,
        where={"source": {"$in": sources}},
    )
    docs, metas = res["documents"][0], res["metadatas"][0]
    scores = reranker.predict([(question, d) for d in docs])
    order = sorted(range(len(docs)), key=lambda i: -scores[i])[:k]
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
            model=GROQ_MODEL, messages=messages,
            temperature=0.2, max_tokens=800, stream=True,
        )
        for part in stream:
            if part.choices and part.choices[0].delta.content:
                yield part.choices[0].delta.content

    elif BACKEND == "hf":
        from huggingface_hub import InferenceClient
        client = InferenceClient(api_key=os.environ["HF_TOKEN"])
        stream = client.chat.completions.create(
            model=HF_MODEL, messages=messages,
            temperature=0.2, max_tokens=400, stream=True,
        )
        for part in stream:
            if part.choices and part.choices[0].delta.content:
                yield part.choices[0].delta.content

    else:  # ollama (local only)
        import ollama
        for part in ollama.chat(
            model=OLLAMA_MODEL, messages=messages, stream=True,
            options={"num_ctx": 2048, "temperature": 0.2, "num_predict": 300},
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
        path = f if isinstance(f, str) else f.name
        msgs.append(f"{os.path.basename(path)}: {ingest(path)} chunks")
    srcs = indexed_sources()
    return "\n".join(msgs), gr.update(choices=srcs, value=srcs)


def respond(message, history, selected):
    history = history + [{"role": "user", "content": message}]
    if col.count() == 0 or not selected:
        history.append({"role": "assistant", "content": "Upload and index a PDF first."})
        yield history, "", ""
        return

    docs, metas = retrieve(message, selected, k=3 if BACKEND == "ollama" else 5)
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
            gr.Markdown(f"Backend: `{BACKEND}`")
        with gr.Column(scale=3):
            try:
                chat = gr.Chatbot(type="messages", height=480)   # Gradio 5.x
            except TypeError:
                chat = gr.Chatbot(height=480)                    # Gradio 6.x (messages is default)
 
            box = gr.Textbox(placeholder="Ask a question about your documents", show_label=False)
            with gr.Accordion("Sources", open=False):
                sources_view = gr.Markdown()

    index_btn.click(index_files, files, [status, selected])
    box.submit(respond, [box, chat, selected], [chat, box, sources_view])

demo.queue().launch(ssr_mode=False)