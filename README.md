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
| `src/retrieval.py` | Rank PDF chunks for the current question and follow-ups |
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

The two PDFs produce 38 chunks across 12 pages. The OpenAI Responses API receives the selected chunk text and recent questions. Each answer claim must include an exact quote from a retrieved chunk. The chatbot displays the filename, page range, and section so the evidence can be checked in context. Retrieval is lexical and can miss paraphrases. A verified quote establishes where the evidence came from, and readers can use it to check whether it supports the generated claim.

## Chat in your browser

From `RAG`, run `python -m pip install -r requirements.txt` and `python -m streamlit run app.py`. If the PDF index is missing or the source PDFs have changed, run `python -m src.ingest` to build or refresh it. Use your `OPENAI_API_KEY` environment variable or enter the key in the sidebar. Each browser session maintains its own conversation, and **Clear conversation** resets it.
