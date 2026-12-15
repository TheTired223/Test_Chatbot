"""Streamlit frontend for the local PDF index and OpenAI answer pipeline."""

import json
import os
import re
from pathlib import Path, PurePosixPath

import streamlit as st
import yaml
from openai import APIError, AuthenticationError, OpenAI, RateLimitError

from src.main import ask
from src.retrieval import ChunkIndex, retrieval_options


ROOT = Path(__file__).resolve().parent


@st.cache_resource
def load_index(path, modified_at):
    # The modification timestamp refreshes the cached index after ingestion.
    chunks = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not chunks:
        raise ValueError("The chunk file is empty.")
    return ChunkIndex(chunks)


def display_message(role, content):
    # Render user and model text as text while retaining wrapping and line breaks.
    escaped = re.sub(r"([\\`*_{}\[\]()<>#+\-.!|~$])", r"\\\1", content)
    with st.chat_message(role):
        st.markdown(escaped.replace("\n", "  \n"))


def main():
    st.set_page_config(page_title="Barbieheimer Chatbot", page_icon="🎬")
    st.title("Barbieheimer Chatbot")
    st.caption("Ask about Barbie or Oppenheimer and check the PDF citations in each answer.")

    config = yaml.safe_load((ROOT / "src" / "config.yaml").read_text(encoding="utf-8"))
    chunk_path = ROOT / config["output_dir"] / "chunks.jsonl"
    try:
        index = load_index(chunk_path, chunk_path.stat().st_mtime_ns)
    except FileNotFoundError:
        st.error("No PDF index found. Run `python -m src.ingest` from the RAG folder, then reload this page.")
        st.stop()
    except (ValueError, KeyError, OSError):
        st.error("The PDF index could not be read. Rebuild it with `python -m src.ingest`.")
        st.stop()

    messages = st.session_state.setdefault("messages", [])
    with st.sidebar:
        st.subheader("Source documents")
        for source in sorted({chunk["source"] for chunk in index.chunks}):
            st.text(PurePosixPath(source).name)
        st.divider()
        api_key = os.environ.get("OPENAI_API_KEY") or st.text_input("OpenAI API key", type="password")
        st.caption("Questions and retrieved PDF passages are sent to OpenAI.")
        if st.button("Clear conversation", disabled=not messages):
            messages.clear()
            st.rerun()

    for role, content in messages:
        display_message(role, content)
    if not api_key.strip():
        st.info("Enter your OpenAI API key in the sidebar to start chatting.")

    prompt = st.chat_input("Ask a question about the PDFs", disabled=not api_key.strip())
    if not prompt or not prompt.strip():
        return
    prompt = prompt.strip()
    previous_questions = [content for role, content in messages if role == "user"][-3:]
    display_message("user", prompt)
    try:
        with st.spinner("Finding evidence in the PDFs…"), OpenAI(api_key=api_key.strip(), timeout=45) as client:
            options = retrieval_options(config, chunk_path.parent, index.chunks)
            reply = ask(client, config["chat_model"], index, prompt, previous_questions, config["retrieval_top_k"],
                        retrieval=options, context_max_words=config["context_max_words"],
                        stream=config["stream_responses"], verify_claims=config["verify_claims"])
    except (OSError, ValueError, KeyError):
        st.error("The retrieval index or settings are invalid. Check config.yaml and rebuild the configured index.")
        return
    except AuthenticationError:
        st.error("OpenAI rejected the API key. Check it and resend your question.")
        return
    except RateLimitError:
        st.error("OpenAI could not accept the request. Check your API quota or try again shortly.")
        return
    except APIError:
        st.error("The OpenAI request failed. Check your connection and model access, then resend your question.")
        return
    messages.extend([("user", prompt), ("assistant", reply)])
    display_message("assistant", reply)


if __name__ == "__main__":
    main()
