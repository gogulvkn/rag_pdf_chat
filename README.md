---
title: RAG PDF Chat
emoji: 📄
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
license: mit
short_description: Chat with PDFs using reranked RAG and page citations
---
# 📄 Chat with your PDFs (RAG)

Ask questions about one or more PDFs and get answers with **page-level citations**. Built from scratch (no LangChain) to understand every step of a RAG pipeline.

**Live demo:** https://huggingface.co/spaces/gogulvkn/rag_pdf_chat

![demo](docs/demo.gif)

## Features
- Multi-PDF upload, with a filter to search only selected documents
- Sentence-aware chunking with overlap, tracked per page
- Two-stage retrieval: vector search (top 15), then cross-encoder reranking (top 5)
- Streaming answers with expandable source chunks (file + page)
- Answers only from the documents; says "I don't know" otherwise
- Switchable LLM backend: Groq, Hugging Face Inference Providers, or local Ollama
- Evaluation scripts for retrieval quality (Hit@k, MRR)

## Architecture
```
PDF → pypdf → chunks (800 chars, 100 overlap) → MiniLM embeddings → ChromaDB
Question → embed → top 15 chunks → cross-encoder rerank → top 5 → LLM → answer + sources
```

## Evaluation
Retrieval is measured with a keyword-match test: a hit means the chunk containing the answer phrase was returned in the top k.

| Set | Setup | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| Auto-generated (15 Qs, 1 doc) | Vector search | 87% | 100% | 100% | 0.922 |
| | + Reranker | 93% | 100% | 100% | 0.967 |
| Hand-written (X Qs, N docs) | Vector search | | | | |
| | + Reranker | | | | |

The auto-generated questions share wording with their source chunks, so the numbers are optimistic. The hand-written set uses paraphrased questions over multiple documents.

Reproduce:
```bash
python eval/make_eval.py   # generate questions from the index
python eval/eval.py        # baseline vs reranked
```

## Run locally
```bash
git clone https://github.com/gogulvkn/rag_pdf_chat
cd rag-pdf-chat
pip install -r requirements.txt

# Groq (free key at console.groq.com)
export GROQ_API_KEY=gsk_...
streamlit run app.py
```
Other backends: `BACKEND=hf` with `HF_TOKEN`, or `BACKEND=ollama` with a pulled model.

## Tech stack
Python, Streamlit, ChromaDB, sentence-transformers (all-MiniLM-L6-v2, ms-marco-MiniLM cross-encoder), pypdf, Groq / Hugging Face / Ollama.

## Limitations and next steps
- Scanned PDFs need OCR (not supported)
- Follow-up questions are not rewritten into standalone queries
- Add hybrid search (BM25 + vectors)
- Larger, hand-labelled evaluation set