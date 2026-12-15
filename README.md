# RAG Chatbot

This workspace is for a retrieval-augmented generation (RAG) chatbot that answers questions using documents you provide.

## Project structure

| Path | Purpose |
|---|---|
| `data/` | Source PDFs, including PDFs in `data/documents/` |
| `output/` | Generated chunks and future indexes |
| `src/ingest.py` | Extract PDF text and write chunks with source metadata |
| `chunking.ipynb` | Run the complete notebook chatbot, with explanations and citation checks |
| `app.py` | Chat with the PDFs in a Streamlit browser interface |
| `src/retrieval.py` | Rank PDF chunks with TF-IDF, BM25, or hybrid retrieval |
| `src/dense_index.py` | Build and incrementally refresh the optional OpenAI embedding index |
| `src/evaluate.py` | Score retrieval and export live answers for manual review |
| `src/main.py` | Request an OpenAI answer and validate its quoted evidence |
| `src/config.yaml` | Document and output paths, plus future retrieval and model settings |
| `requirements.txt` | Dependencies for local PDF ingestion |

## Process the PDFs

Run from `RAG` in your Python environment.

```powershell
python -m pip install -r requirements.txt
python -m src.ingest
```

The command writes `output/chunks.jsonl` with one record per chunk. Each record includes its ID, relative PDF path, section name, PDF page numbers, word count, and text. Recursive chunking keeps each configured section separate and packs whole PDF text blocks when they fit. An oversized block is split at sentence boundaries. Any oversized sentence is split at clause boundaries, with word windows as the final fallback. The defaults are 280 words per chunk and up to 40 words of overlap, carried as a final sentence when it fits in the next chunk. The heading list and limits are in `src/config.yaml`.

## Chat in the notebook

Open [chunking.ipynb](chunking.ipynb) in VS Code with the environment where you installed the requirements, then select **Run All**. The notebook processes both PDFs, builds a local TF-IDF index, and starts an interactive chat. Set `OPENAI_API_KEY` in the environment or provide it in the hidden prompt. Type `quit` to stop. `src/config.yaml` controls the OpenAI model and how many passages are retrieved.

The two PDFs produce 38 chunks across 12 pages. The OpenAI Responses API receives selected chunk text and recent questions. Each answer claim must include an exact quote from a retrieved chunk. A second model call checks whether the quote supports the claim. The chatbot displays the filename, page range, and section for review.

## Chat in your browser

When the first search produces no verifiable answer, the chatbot asks for one alternative query. A second answer is attempted only if new evidence fits the context budget. It keeps the original film scope when specified and applies the same claim and citation checks. Clearly unrelated requests, clarification requests, and supported partial answers do not trigger a retry.

From `RAG`, run `python -m pip install -r requirements.txt` and `python -m streamlit run app.py`. If the PDF index is missing or the source PDFs have changed, run `python -m src.ingest` to build or refresh it. Use your `OPENAI_API_KEY` environment variable or enter the key in the sidebar. Each browser session maintains its own conversation, and **Clear conversation** resets it.

The model routes each free-form question using the PDF catalog and recent conversation. It can select an overview, rewrite a specific question for search, request clarification, or decline a clearly unrelated request. For relevant questions, the answer prompt uses a warm, enthusiastic movie-expert tone. Fictional few-shot examples demonstrate how to cite evidence, decline, and answer partially supported questions. PDF-backed claims still require validated quotes. Partial answers explain what the PDFs establish and flag missing details. Unsupported questions receive the no-evidence message.

## Pipeline design and trade-offs

| Stage | Options | Choice for these PDFs |
|---|---|---|
| Document encoding | PyMuPDF, pdfplumber, pypdf, Unstructured, or OCR | Both film PDFs have a text layer and section headings across 12 pages. PyMuPDF retains positioned blocks and page numbers. Optional OCR requires a local Tesseract installation. Table extraction and a two-column split are configurable for other layouts. Inspect their output on new files because layout heuristics can misread tables or reading order. |
| Cleaning and chunking | Fixed windows, sentence splitting, semantic shifts, section-based or parent-child chunks | Section-aware recursive splitting keeps paragraphs together and falls back to sentences, clauses, and words. The initial cap is 280 words, with up to 40 words of overlap when a complete final sentence fits. This approximates the requested token range for English prose. It is a word cap and does not guarantee a token count or overlap percentage. Cleaning removes repeated margin lines, repairs wrapped hyphens conservatively, and merges duplicate passages within a source and section. |
| Embedding and indexing | Sparse TF-IDF, BM25 or SPLADE, dense BGE/E5 or hosted embeddings, and ColBERT late interaction | TF-IDF is the default. Optional OpenAI dense vectors support paraphrases and are cached by model and chunk content. For 38 chunks, a local flat index and exact search are simple. FAISS, Chroma, Qdrant, or pgvector can help at larger scale. IVF and HNSW trade exact recall for speed, and product quantization trades precision for smaller storage. The lexical structures are rebuilt from the persisted chunk file at startup and cached by Streamlit. |
| Query encoding and search | Standalone rewriting, expansion, decomposition, step-back prompts, HyDE, exact or approximate search | Encode the query with the same model as the documents. An LLM router uses recent questions and the PDF catalog to resolve references, rewrite queries, select overviews, or ask for clarification. This adds an API call. If routing output is incomplete, lexical search uses the original question and available film context. Exact search uses cosine similarity for TF-IDF and normalized dense vectors, and BM25 uses weighted term matches. |
| Retrieval | Top-k, score thresholds, metadata filters, MMR, parent retrieval and cross-encoder reranking | Filter explicitly named films, reserve evidence from both PDFs for comparisons, and remove exact duplicate passages. Hybrid mode uses reciprocal rank fusion so BM25 and cosine scores need no common scale. It rejects dense similarities below the configurable floor. A cross-encoder could improve ranking if the evaluation set shows persisting misses. |
| Prompt augmentation | Stuffing, map-reduce, refine, or map-rerank | Stuff ranked chunks up to a configurable context word budget. The prompt labels each passage with its file, page range, and section, and treats PDF text as data. A larger corpus may need reranking or compression before prompting. |
| Generation | Hosted or local LLM, low temperature where supported, streaming and conversation memory | The configured OpenAI reasoning model uses its supported defaults. The app sends up to three prior questions and verifies cited quotes against the supplied passages. Optional streaming buffers the API output until citation and claim checks finish. Claim verification adds latency and cost and can still miss subtle grounding errors. |

### Enable hybrid retrieval

Set `OPENAI_API_KEY` in the environment, then run from `RAG`:

```powershell
python -m src.ingest
python -m src.dense_index
```

Set `retrieval_mode: hybrid` in `src/config.yaml` and restart the app. Dense indexing sends chunk text to OpenAI. Re-run the two commands after adding, updating, or removing a PDF. The dense index reuses unchanged vectors, embeds new content, and drops removed chunks. Changing the embedding model triggers a rebuild. The app reports a stale index instead of mixing embeddings from different models.

### Evaluate retrieval and answers separately

Use `python -m src.evaluate --generate --no-retry` for a live no-retry baseline. It saves `output/generation_review_no_retry.jsonl` separately from the default run. Compare the same questions under both settings and track correct cited answers, false refusals, unsupported claims, and latency. Offline retrieval scores use a single search with labeled routing.

Run `python -m src.evaluate --k 5`. The labeled questions in `data/evaluation.yaml` exercise both films, comparisons, broad overviews, and follow-ups. With labeled routing on the nine answerable questions, TF-IDF achieved Recall@5 **0.889**, Precision@5 **0.244**, MRR@5 **0.800**, and nDCG@5 **0.780**. BM25 scored **0.778**, **0.222**, **0.778**, and **0.737**, respectively. The set is small, so use it as a regression check and review labels when chunking changes.

With an API key, run `python -m src.evaluate --generate` to export answers and citations to `output/generation_review.jsonl`. The review includes unsupported questions that should receive the no-evidence message. Score each answer on three axes: faithfulness (each claim follows from its citation), answer relevance (the response addresses the question), and correctness (it matches the reference facts). Use 0 for a failure, 1 for partial credit, and 2 for a pass. The review fields start empty. Live generation quality and hybrid ranking need to be measured with real API responses.
