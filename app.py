"""Run with python -m streamlit run app.py from the project folder."""
import streamlit as st

from src.assistant import answer_question
from src.paths import DOCUMENTS, MODEL
from src.predict import load_model
from src.retrieval import DocumentIndex, document_signature, load_sections, read_settings

st.set_page_config(page_title="Northline | Support desk", page_icon=":material/forum:", layout="centered")


@st.cache_resource(show_spinner=False)
def cached_model(signature):
    return load_model()


@st.cache_resource(show_spinner=False)
def cached_index(signature, features):
    sections, warnings = load_sections()
    return DocumentIndex(sections, features), warnings


def render_reply(reply):
    st.write(reply["answer"])
    if reply["source"]:
        section = reply["source"]
        st.markdown(f"**Source** · {section.document} / {section.heading}")
        with st.expander("Read source section"):
            st.caption(f"{section.section_id} · cosine similarity {reply['hits'][0]['similarity']:.3f}")
            st.text(section.text)
    intent = reply["intent"]
    if intent:
        score = f"{intent['score']:.1%}" if intent["score_type"] == "Probability" else f"{intent['score']:.3f}"
        st.caption(f"Predicted intent · {intent['intent']}   |   {intent['score_type']} · {score}")
    with st.expander("Inspect top 3 matches"):
        for hit in reply["hits"]:
            section = hit["section"]
            st.markdown(f"**{section.heading}** · {hit['similarity']:.3f}")
            st.caption(f"{section.section_id} · {section.document}")


st.session_state.setdefault("history", [])
st.markdown("**NORTHLINE**  /  CUSTOMER CARE")
st.title("Support desk")
st.write("Ask a question about your order, account or a Northline policy. Open a source to check the answer.")
with st.sidebar:
    st.header("Support library")
    if st.button("Reset conversation", icon=":material/restart_alt:", use_container_width=True):
        st.session_state.history = []
    rebuild = st.button("Rebuild document index", icon=":material/refresh:", use_container_width=True)
    if rebuild:
        cached_index.clear()
    signature = document_signature()
    with st.expander(f"Available documents ({len(signature)})"):
        for name, _, _ in signature:
            st.text(name)
    st.caption("Edit the local Markdown or TXT files in documents/, then rebuild to refresh search.")

try:
    with st.spinner("Opening support library…"):
        settings = read_settings()
        index, warnings = cached_index(signature, settings["features"])
    if rebuild:
        st.sidebar.success(f"Indexed {len(index.sections)} sections.")
    for warning in warnings:
        st.warning(warning)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Could not build the support index. {exc} Check documents/ and run python -m src.tune_retrieval.")
    st.stop()

try:
    model = cached_model(MODEL.stat().st_mtime_ns if MODEL.is_file() else None)
except Exception as exc:
    model = None
    st.warning(f"Could not read the local model ({type(exc).__name__}).")
if model is None:
    st.warning("Intent prediction is unavailable. Run python -m src.preprocess and python -m src.train. Document search is ready.")

example = None
if not st.session_state.history:
    st.subheader("Try a question")
    for sample in ["How can I download a receipt?", "My checkout page is blank.", "Who designed your logo?"]:
        if st.button(sample, icon=":material/chat_bubble_outline:"):
            example = sample

for message in st.session_state.history:
    with st.chat_message("user"):
        st.write(message["question"])
    with st.chat_message("assistant"):
        render_reply(message["reply"])

typed = st.chat_input("Ask a support question")
question = typed if typed is not None else example
if question is not None:
    if question.strip():
        with st.spinner("Searching the support library…"):
            reply = answer_question(question, model, index, settings)
        st.session_state.history.append({"question": question.strip(), "reply": reply})
        st.rerun()
    else:
        st.info("Enter a support question.")
