---
title: RAG PDF Chat
emoji: 📄
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
license: mit
short_description: Chat with PDFs using reranked RAG and page citations
---

# 📄 RAG PDF Chat

Ask questions about one or more PDFs and get answers with **page-level citations**.
The pipeline is written from scratch (no LangChain or LlamaIndex) so that every step of Retrieval-Augmented Generation is visible and testable.

- **Live demo:** https://huggingface.co/spaces/gogulvkn/rag_pdf_chat
- **Source code:** https://github.com/gogulvkn/rag_pdf_chat

![demo](docs/demo.gif)

---

## Table of contents

1. [Overview](#overview)
2. [Features](#features)
3. [Architecture](#architecture)
4. [How it works](#how-it-works)
5. [Tech stack](#tech-stack)
6. [Project structure](#project-structure)
7. [Run locally](#run-locally)
8. [Configuration](#configuration)
9. [Deploy to Hugging Face Spaces](#deploy-to-hugging-face-spaces)
10. [Evaluation](#evaluation)
11. [Usage tips](#usage-tips)
12. [Limitations](#limitations)
13. [Roadmap](#roadmap)
14. [Troubleshooting](#troubleshooting)
15. [License](#license)

---

## Overview

Large language models do not know the contents of your private documents, and they can invent answers when they do not know something.
RAG solves this by **retrieving** the most relevant passages from your documents first and asking the model to answer **only from those passages**.

This project implements that idea end to end:

1. Extract text from PDFs and split it into overlapping chunks.
2. Embed each chunk and store it in a vector database.
3. For each question, retrieve candidate chunks, **rerank** them with a cross-encoder, and keep the best few.
4. Send those chunks to an LLM with a strict "answer only from the context" prompt.
5. Stream the answer back, together with the source file and page of every passage used.

---

## Features

- **Multi-PDF support.** Upload several documents and search them together or one at a time.
- **Page-level citations.** Every answer comes with the file name, page number, and passage text.
- **Two-stage retrieval.** Fast vector search, then cross-encoder reranking for precision.
- **Grounded answers.** If the answer is not in the documents, the app says so instead of guessing.
- **Streaming responses** for a responsive chat experience.
- **Switchable LLM backend.** Groq (default), Hugging Face Inference Providers, or local Ollama, selected with one environment variable.
- **Built-in evaluation scripts** that measure retrieval quality (Hit@k and MRR) with and without the reranker.
- **Sample document auto-indexed** on startup so the demo works immediately.

---

## Architecture

```
                 ┌───────────────────────── Indexing ─────────────────────────┐
  PDF files ───► │ pypdf (per page) ─► chunker ─► MiniLM embeddings ─► ChromaDB │
                 └────────────────────────────────────────────────────────────┘

                 ┌───────────────────────── Question answering ───────────────┐
  Question ───►  │ embed ─► vector search (top-N, filtered by selected files)  │
                 │      ─► cross-encoder rerank ─► top-k chunks                │
                 │      ─► prompt (context + question) ─► LLM (streaming)     │
                 └──────────────────────────────┬─────────────────────────────┘
                                                ▼
                               Answer + sources (file, page, passage)
```

---

## How it works

### 1. Ingestion

- Text is extracted page by page with **pypdf**, so every chunk keeps its page number.
- The chunker splits on sentence and line boundaries into chunks of about **600 characters with 100 characters of overlap**. Bullet points and table-like lines stay together where possible, and the overlap keeps context across chunk borders.
- Each chunk is embedded with **`all-MiniLM-L6-v2`** (384-dimension vectors) and stored in **ChromaDB** with metadata `{source, page}`. The collection uses cosine distance.
- Chunk IDs are `<file>-p<page>-<index>` and writes use `upsert`, so re-indexing the same file does not create duplicates.

### 2. Retrieval

1. The question is embedded with the same model.
2. ChromaDB returns a pool of candidate chunks, filtered to the documents ticked in **Search in**. The pool is at least 15 chunks and grows with the number of selected documents.
3. A cross-encoder (**`cross-encoder/ms-marco-MiniLM-L-6-v2`**) scores every (question, chunk) pair jointly, which is more accurate than comparing embeddings alone.
4. The top **6** chunks (4 for the Ollama backend) are kept.

### 3. Generation

The prompt tells the model to answer using only the supplied context and to reply *"I don't know based on the document."* when the answer is missing. The response is streamed token by token, and the chunks used are shown in the **Sources** panel.

### 4. Why two-stage retrieval?

Bi-encoders (embeddings) are fast but compare question and passage separately. Cross-encoders read both together and rank much better, but they are too slow to run over every chunk. Using the bi-encoder to shortlist and the cross-encoder to re-order gives most of the quality at a small cost.

---

## Tech stack

| Layer | Tool |
|---|---|
| UI | Gradio |
| PDF parsing | pypdf |
| Embeddings | sentence-transformers, `all-MiniLM-L6-v2` |
| Reranker | sentence-transformers CrossEncoder, `ms-marco-MiniLM-L-6-v2` |
| Vector database | ChromaDB |
| LLM backends | Groq (`openai/gpt-oss-20b`), Hugging Face Inference Providers, Ollama |
| Hosting | Hugging Face Spaces |

---

## Project structure

```
rag_pdf_chat/
├── app.py                 # Gradio app: ingestion, retrieval, generation, UI
├── requirements.txt       # Python dependencies
├── README.md              # This file (also the Hugging Face Space config)
├── LICENSE                # MIT
├── .gitignore
├── data/
│   └── sample.pdf         # Demo document, indexed automatically on startup
├── eval/
│   ├── make_eval.py       # Generates test questions from the indexed chunks
│   ├── eval.py            # Hit@k and MRR, vector search vs reranked
│   └── eval_set.json      # Test questions with expected keywords
└── docs/
    ├── demo.gif
    └── architecture.png
```

---

## Run locally

**Requirements:** Python 3.10+ and a free [Groq API key](https://console.groq.com) (or Ollama for fully offline use).

```cmd
git clone https://github.com/gogulvkn/rag_pdf_chat.git
cd rag_pdf_chat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Set your key and start the app (Windows CMD):

```cmd
set GROQ_API_KEY=your_key_here
set BACKEND=groq
python app.py
```

macOS / Linux:

```bash
export GROQ_API_KEY=your_key_here
export BACKEND=groq
python app.py
```

Open http://127.0.0.1:7860, upload one or more PDFs, click **Index**, and start asking questions.

### Using Ollama instead (offline)

```cmd
ollama pull qwen2.5:1.5b
pip install ollama
set BACKEND=ollama
python app.py
```

### Using Hugging Face Inference Providers

```cmd
set HF_TOKEN=your_token_here
set BACKEND=hf
python app.py
```

This backend needs Inference Providers credits on your Hugging Face account.

---

## Configuration

All settings are environment variables.

| Variable | Default | Purpose |
|---|---|---|
| `BACKEND` | `groq` | LLM backend: `groq`, `hf`, or `ollama` |
| `GROQ_API_KEY` | none | Required for the `groq` backend |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model name |
| `HF_TOKEN` | none | Required for the `hf` backend |
| `HF_MODEL` | `meta-llama/Llama-3.1-8B-Instruct` | Hugging Face model name |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Local Ollama model name |
| `DB_PATH` | `./db` | Where ChromaDB stores its index |
| `SAMPLE_PDF` | `data/sample.pdf` | Document indexed on first start |

Model names on hosted providers change over time. If you get a "model does not exist" error, check the provider's current model list and set the matching variable.

---

## Deploy to Hugging Face Spaces

1. Create a new Space with the **Gradio** SDK and the **Blank** template.
2. Add `GROQ_API_KEY` under **Settings → Variables and secrets** as a **secret**. Optionally add the variable `BACKEND=groq`.
3. Push this repository to the Space:

   ```cmd
   git remote add space https://huggingface.co/spaces/<username>/<space-name>
   git push space main
   ```

4. Restart the Space after changing secrets. Use an HF token with **write** access as the git password.

Notes for the free tier:

- The `README.md` header at the top of this file is the Space configuration (`sdk`, `sdk_version`, `app_file`). Keep it as the first lines of the file.
- On **ZeroGPU** hardware, Spaces expect a `@spaces.GPU` function at startup. `app.py` includes a harmless stub so the Space boots, and the embedding and reranking models are loaded on CPU because this app does not need a GPU.
- Free Spaces sleep when idle and take around a minute to wake up.
- `db/` is not committed. The index is created at runtime and the sample PDF is re-indexed on every cold start.

---

## Evaluation

Retrieval quality is measured separately from the LLM, so results do not depend on API limits or model choice.

**Method.** Each test case is a question plus a short keyword that must appear in the correct chunk. For every question, the script retrieves candidate chunks and finds the rank of the first chunk containing the keyword.

- **Hit@k:** share of questions whose correct chunk is in the top k.
- **MRR:** mean reciprocal rank, which rewards placing the correct chunk higher.

**Results** (15 auto-generated questions, one document, earlier 800-character chunking configuration):

| Setup | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Vector search only | 87% | 100% | 100% | 0.922 |
| Vector search + reranker | 93% | 100% | 100% | 0.967 |
| Hand-written paraphrased set (multi-document) | _to be added_ | | | |

**How to read this honestly.** The auto-generated questions were produced from the chunks themselves, so they share wording with the answers and make retrieval look easier than real use. The reranker fixed one ranking error on this set, which is encouraging but too small a sample to claim a precise improvement. A hand-written, paraphrased, multi-document set is the next step.

**Reproduce:**

```cmd
set GROQ_API_KEY=your_key_here
python eval/make_eval.py     # writes eval/eval_set.json from the indexed chunks
python eval/eval.py          # prints the vector vs reranked comparison table
```

Index your PDFs with the app first, then close the app before running the eval, because ChromaDB works best with one process at a time. Review `eval_set.json` and delete weak or ambiguous questions.

---

## Usage tips

- Tick or untick files under **Search in** to ask about a single document or all of them.
- Name the document in your question when several are indexed, for example: *"What does the conversation guide say about silence?"*. Vague phrases such as "this document" are ambiguous with more than one file.
- Open **Sources** after an answer to check which file and page it came from.
- Ask for specific facts. Broad questions like "summarize everything" retrieve only a handful of chunks and give partial answers.
- Avoid uploading sensitive documents to the public demo: passages are sent to a third-party LLM API, and uploads are visible to other visitors until the Space restarts.

---

## Limitations

- **No OCR.** Scanned or image-only PDFs produce no text and cannot be indexed.
- **Shared index.** The demo uses one index for all visitors, so uploaded documents are visible to everyone until the Space restarts.
- **No conversation memory in retrieval.** Each question is searched on its own, so follow-ups such as "and what about the second one?" are not rewritten into standalone queries.
- **Layout loss.** Complex tables, multi-column pages, and figures are flattened to plain text by pypdf.
- **Small evaluation set.** Current numbers come from a small auto-generated set (see above).
- **Free-tier rate limits.** The Groq free tier limits requests and tokens per minute.

---

## Roadmap

- [ ] Per-session indexes so visitors only see their own uploads
- [ ] Query rewriting for follow-up questions
- [ ] Hybrid search (BM25 plus vectors)
- [ ] Hand-written multi-document evaluation set, plus answer-quality checks
- [ ] OCR fallback for scanned PDFs
- [ ] Source highlighting inside the PDF page

---

## Troubleshooting

| Problem | Likely cause and fix |
|---|---|
| `KeyError: 'GROQ_API_KEY'` | The key is not set. Set it in your terminal (local) or as a secret (Space), then restart. |
| `LLM error ... model does not exist` | The model name was retired. Set `GROQ_MODEL` to a current model from the provider's list. |
| `402 Payment Required` (hf backend) | Hugging Face Inference credits are used up. Use `BACKEND=groq` or `ollama`. |
| `Chatbot.__init__() got an unexpected keyword argument 'type'` | Gradio 6 removed that argument. The app already handles both versions. Update to the latest `app.py`. |
| Answers say "I don't know" with several PDFs | Check the **Sources** panel. Name the document in the question, and make sure the file is ticked under **Search in**. |
| A PDF indexes 0 chunks | It is probably scanned or image-only and needs OCR. |
| Space shows `runtime error: No @spaces.GPU function` | ZeroGPU hardware needs the `@spaces.GPU` stub in `app.py`. |
| Slow answers on local Ollama | Use a smaller model, or switch to the Groq backend. |
| `git push` rejected (non-fast-forward) | The remote has commits you lack. `git pull --no-rebase`, resolve conflicts, then push. |

---

## License

Released under the [MIT License](LICENSE). The sample document in `data/` keeps its own license; see its source for terms. The embedding and reranking models are published by their authors under their own licenses.

---

## Author

**Kamatchinathan**, GitHub: [@gogulvkn](https://github.com/gogulvkn)

Built as a hands-on project while moving from PHP backend development into AI engineering.
