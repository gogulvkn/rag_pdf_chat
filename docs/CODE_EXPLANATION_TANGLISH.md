# RAG PDF Chat: Simple Code Explanation (Tanglish)

Idhu `app.py` code-a simple Tanglish-la explain pannura doc. Beginner-ku puriyura maathiri function by function ezhudhi irukken.

- Live demo: https://huggingface.co/spaces/gogulvkn/rag_pdf_chat
- Code: https://github.com/gogulvkn/rag_pdf_chat

---

## 1. Indha app enna pannum?

1. Neenga PDF upload pannuveenga.
2. Oru question kekkuveenga.
3. App andha PDF-la irundhu **sariyaana paragraph-a thedi**, athai AI-kitta kuduthu, **answer + page number** kaattum.
4. PDF-la answer illa na, "I don't know" nu solum. Suthama guess pannadhu.

**RAG** nu naama solrathu: **R**etrieval (thedi edukkradhu) + **A**ugmented **G**eneration (athoda answer ezhudhradhu).

---

## 2. Periya picture (flow)

```
INDEXING (PDF-a ready pannradhu)
PDF -> pages -> chunks (chinna tukkadu) -> embeddings (numbers) -> ChromaDB-la store

QUESTION (answer edukkradhu)
Question -> vector search -> rerank -> best 6 chunks -> LLM (Groq) -> answer + sources
```

Library maathiri yosinga: PDF = periya book. Chunks = book-oda chinna paragraphs. ChromaDB = index card box. Question vandha, sariyaana index cards-a edutthu, AI-kitta kuduthu answer ezhudha solrom.

---

## 3. Mukkiyamaana words

| Word | Simple meaning |
|---|---|
| **Chunk** | PDF text-a chinna chinna tukkadaa (600 characters) vetti vaikkradhu |
| **Embedding** | Oru text-oda artham-a numbers list-aa maathradhu (384 numbers). Onnu pola artham irundha, numbers-um onnu pola irukkum |
| **Vector database (ChromaDB)** | Embeddings-a store panni, "idhu-kku close-aana text edhu?" nu thedura database |
| **Reranker** | Thedi eduttha chunks-la, question-ku evlo match nu mark potu, best-a mela vaikkum |
| **Prompt** | AI-kku naama kudukkura instruction + context + question |
| **Streaming** | Answer muzhusaa ready aagura varaikkum wait pannaama, word word-aa varudhu |
| **Backend** | Edha AI model use pannrom (Groq / Hugging Face / Ollama) |

---

## 4. Code part by part

### 4.1 Imports and config

```python
BACKEND = os.getenv("BACKEND", "groq")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
```

- `os.getenv("BACKEND", "groq")` -> environment variable-a padikkum. Illa na default `"groq"`.
- Idhunaala code-a maathaama, settings-la `BACKEND=ollama` nu poda, vera AI use aagum.
- API key (`GROQ_API_KEY`) code-kulla ezhudha koodadhu. Space-la **secret**-aa podanum.

### 4.2 `spaces` stub (ZeroGPU kaaga)

```python
@spaces.GPU
def _gpu_stub():
    return None
```

Hugging Face ZeroGPU Space-la, oru `@spaces.GPU` function irundha dhaan app start aagum. Namma app-ku GPU thevai illa, so idhu verum "dummy" function. Yaarum call pannaadhu.

### 4.3 Models load pannradhu

```python
embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
col = chromadb.PersistentClient(path=DB_PATH).get_or_create_collection("docs_v2", ...)
```

- `embedder` -> text-a numbers-aa maathum model.
- `reranker` -> question + chunk rendaiyum serthu padichu score kudukkum model.
- `col` -> ChromaDB collection (table maathiri). Chunks ellaam idhula store aagum.
- `device="cpu"` -> GPU use pannaama CPU-la odu nu solrom.

### 4.4 `chunk()`: text-a tukkadaa vettradhu

```python
def chunk(text, size=600, overlap=100):
```

- Oru page text-a vaangi, **600 characters**-ku oru chunk-aa pirikkum.
- **overlap=100** -> adutha chunk-oda aarambathula, munnadi chunk-oda kadaisi 100 characters-um irukkum. Appo oru sentence nadula vetti pona kooda artham poidaadhu.
- Bullet points (`•`, `-`) and table rows (`|`) pudhu line-la vechukkum.
- Page-la text illa na (scanned PDF) `[]` return aagum.

### 4.5 `ingest()`: PDF-a database-la podradhu

```python
for page_no, page in enumerate(reader.pages, start=1):
    for i, c in enumerate(chunk(page.extract_text() or "")):
        ids.append(f"{name}-p{page_no}-{i}")
        docs.append(c)
        metas.append({"source": name, "page": page_no})
```

Ovvoru page-um padikkum -> chunks aakkum -> ovvoru chunk-kum:
- **id**: `guide.pdf-p2-3` (file, page, chunk number)
- **text**: chunk-oda content
- **metadata**: file name + page number (citation-ku idhu dhaan use aagum)

Kadaisila:
```python
col.upsert(ids=ids, documents=docs, embeddings=embedder.encode(docs).tolist(), metadatas=metas)
```
- `embedder.encode(docs)` -> ella chunks-um numbers aagum.
- `upsert` -> already irundha update pannum, illa na pudhusaa serkum. Adhunaala same PDF-a rendu thadavai index panna duplicate varaadhu.

### 4.6 `retrieve()`: sariyaana chunks-a thedradhu

Idhu dhaan RAG-oda **heart**. Rendu stage:

**Stage 1: vector search**
```python
res = col.query(
    query_embeddings=embedder.encode([question]).tolist(),
    n_results=effective_pool,
    where={"source": {"$in": sources}},
)
```
- Question-aiyum numbers-aa maathi, database-la close-aana chunks-a (15+) edukkum.
- `where=...` -> neenga tick panna files-la mattum thedum.

**Stage 2: rerank**
```python
scores = reranker.predict([(question, d) for d in docs])
order = sorted(range(len(docs)), key=lambda i: -scores[i])[:top_k]
```
- Ovvoru chunk-kum score podum. Adhiga score = adhiga match.
- `-scores[i]` -> minus podradhaala, periya score mudhalla varum.
- Top **6** chunks mattum edukkum.

Terminal/Logs-la `[RETRIEVE] ...` nu print aagum. Answer thappaa vandha, mudhalla idhai paarunga: sariyaana chunk vandhucha nu theriyum.

### 4.7 `build_prompt()`: AI-kku instruction

```python
return f"""Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the document."
Context:
{context}
Question: {question}
Answer:"""
```

- "Context-la irukkradhai mattum use pannu" nu solrom. Adhunaala AI kathai kattaadhu.
- Answer illa na "I don't know" nu solla solrom.

### 4.8 `stream_answer()`: AI-kitta kekkradhu

```python
if BACKEND == "groq":
    ...
elif BACKEND == "hf":
    ...
else:  # ollama
    ...
```

- `BACKEND` value-a poruththu, Groq / Hugging Face / Ollama-la edhaavadhu call aagum.
- `yield` use pannradhaala, AI oru oru word-aa tharum podhu udane screen-la kaattum (typing effect).
- `temperature=0.2` -> randomness kammi, so answer document-kku ottiye irukkum.

### 4.9 `index_files()`: Index button

- Upload panna ella PDFs-ukkum `ingest()` call pannum.
- Oru file fail aanaalum, matha files-a continue pannum (`try/except`).
- Kadaisila "Search in" checkboxes-a refresh pannum.

### 4.10 `respond()`: question-ku answer tharadhu

Step by step:
1. User question-a chat-la serkkum.
2. PDF index aagala na, "Upload and index a PDF first." nu solum.
3. `retrieve()` -> best chunks.
4. `format_sources()` -> Sources panel-ku text.
5. `stream_answer()` -> AI answer words varum podhu, `yield` pannum, screen update aagum.
6. Edhaavadhu error (API key illa, model name thappu) vandha, chat-laye `LLM error: ...` nu kaattum, app crash aagaadhu.

### 4.11 UI (Gradio)

```python
index_btn.click(index_files, files, [status, selected])
box.submit(respond, [box, chat, selected], [chat, box, sources_view])
demo.queue().launch(ssr_mode=False)
```

- `click(function, inputs, outputs)` -> button click pannina, andha function odum, result screen-la varum.
- `box.submit` -> Enter press pannina `respond` odum.
- `queue()` -> streaming-ku thevai.
- `ssr_mode=False` -> Space-la process nikkaama irukka.

---

## 5. Oru question vandha enna nadakkum?

Example: "Quiet moments-ah epdi handle pannradhu?"

1. `respond()` start aagum.
2. Question numbers-aa maarum.
3. ChromaDB-la close-aana 15+ chunks varum.
4. Reranker mark podum, top 6 select aagum.
5. 6 chunks + question serthu prompt ready aagum.
6. Groq-ku anuppum, answer word word-aa varum.
7. Sources panel-la file name + page number kaattum.

---

## 6. Run panna commands (Windows CMD)

```cmd
cd rag_pdf_chat
.venv\Scripts\activate
set GROQ_API_KEY=your_key
set BACKEND=groq
python app.py
```

Browser-la `http://127.0.0.1:7860` open pannunga.

---

## 7. Common problems and solution

| Problem | Reason | Solution |
|---|---|---|
| `KeyError: 'GROQ_API_KEY'` | Key set pannala | CMD-la `set GROQ_API_KEY=...`; Space-la secret add pannu |
| `model does not exist` | Model name maariduchu | `GROQ_MODEL` maathu |
| "I don't know" varudhu | Sariyaana chunk kidaikkala | Logs-la `[RETRIEVE]` paaru; question-la document peru sollu |
| PDF 0 chunks | Scanned PDF (OCR illa) | Text irukkura PDF use pannu |
| `git push` reject | Remote-la vera commit irukku | `git pull` pannu, illa na `--force` (solo repo-na mattum) |
| ZeroGPU error | `@spaces.GPU` function illa | Stub function irukka paaru |

---

## 8. Interview-la epdi solradhu (30 seconds)

> "Naan oru RAG app senjen. PDF-a chunks-aa pirichu, MiniLM embeddings-aa maathi ChromaDB-la store pannen. Question vandha vector search pannitu, cross-encoder reranker-la top 6 chunks edukkuren. Adhai Groq LLM-kitta context-aa kuduthu, 'document-la irukkradhai mattum use pannu' nu solren. Answer-oda sethu file name, page number-um kaattuven. Retrieval quality-a Hit@k, MRR vechu measure pannen: reranker-aala Hit@1 87%-la irundhu 93% aachu. Hugging Face Spaces-la deploy pannen."

---

## 9. Next improvement

- Prompt-la ovvoru chunk-kum `[file, page]` label podanum (multi-PDF-ku nalladhu).
- Per-session index (oru user upload panna, matha users-ku theriyaadhu).
- Follow-up questions-ku query rewriting.
- Hybrid search (BM25 + vectors).
