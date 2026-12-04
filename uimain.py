import os
import uuid
import tempfile
import streamlit as st
from main import build_vectorstore, get_rag_chain, get_embeddings, MAX_FILES

st.set_page_config(page_title="DocTraceAI", page_icon="📑", layout="centered")


@st.cache_resource
def load_embeddings():
    return get_embeddings()


embeddings = load_embeddings()

# Initialize session state
if "chats" not in st.session_state:
    first_id = str(uuid.uuid4())
    st.session_state.chats = {first_id: {"title": "New Chat", "messages": []}}
    st.session_state.active_id = first_id

if "rag_chain" not in st.session_state:
    st.session_state.rag_chain = None
if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []


def new_chat():
    cid = str(uuid.uuid4())
    st.session_state.chats[cid] = {"title": "New Chat", "messages": []}
    st.session_state.active_id = cid


def delete_chat(cid: str):
    del st.session_state.chats[cid]
    if not st.session_state.chats:
        new_chat()
    elif st.session_state.active_id == cid:
        st.session_state.active_id = list(st.session_state.chats.keys())[-1]


# Sidebar
with st.sidebar:
    st.title("📑 DocTraceAI")
    if st.button("+ New Chat", use_container_width=True, type="primary"):
        new_chat()
        st.rerun()

    st.divider()
    st.subheader("Documents")
    files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    if not files:
        st.session_state.rag_chain = None
        st.session_state.indexed_files = []
    elif len(files) > MAX_FILES:
        st.error(f"Max {MAX_FILES} PDFs allowed.")
    else:
        names = [f.name for f in files]
        if names != st.session_state.indexed_files:
            with st.spinner("Indexing PDFs..."):
                try:
                    with tempfile.TemporaryDirectory() as tmp:
                        paths = []
                        for f in files:
                            p = os.path.join(tmp, f.name)
                            with open(p, "wb") as out:
                                out.write(f.getbuffer())
                            paths.append(p)

                        vs = build_vectorstore(paths, embeddings)
                        st.session_state.rag_chain = get_rag_chain(vs)
                        st.session_state.indexed_files = names
                    st.success(f"Indexed {len(names)} PDF(s)")
                except Exception as e:
                    st.session_state.rag_chain = None
                    st.session_state.indexed_files = []
                    st.error(str(e))

    st.divider()
    st.subheader("Sessions")
    for cid, chat in reversed(list(st.session_state.chats.items())):
        col1, col2 = st.columns([0.8, 0.2])
        active = cid == st.session_state.active_id
        if col1.button(
            chat["title"],
            key=f"sel_{cid}",
            use_container_width=True,
            type="primary" if active else "secondary"
        ):
            st.session_state.active_id = cid
            st.rerun()
        if col2.button("🗑️", key=f"del_{cid}", help="Delete session"):
            delete_chat(cid)
            st.rerun()

# Main Workspace
current = st.session_state.chats[st.session_state.active_id]

head_col, clear_col = st.columns([0.82, 0.18])
head_col.header("DocTraceAI")
if current["messages"] and clear_col.button("Clear", use_container_width=True):
    current["messages"] = []
    current["title"] = "New Chat"
    st.rerun()

if st.session_state.indexed_files:
    st.caption(f"🟢 Active Context: {', '.join(st.session_state.indexed_files)}")
else:
    st.caption("🟡 Upload readable PDFs in the sidebar to begin")

for msg in current["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question from your PDFs..."):
    if not st.session_state.rag_chain:
        st.warning("Please upload a valid PDF from the sidebar first.")
    else:
        if not current["messages"]:
            current["title"] = prompt[:28] + ("..." if len(prompt) > 28 else "")

        current["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents..."):
                try:
                    reply = st.session_state.rag_chain.invoke(prompt)
                except Exception as e:
                    reply = f"⚠️ Error generating answer: {e}"
                st.markdown(reply)

        current["messages"].append({"role": "assistant", "content": reply})
        st.rerun()