import uuid
import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)


# Send requests to our existing FastAPI backend.
def call_api(method, endpoint, **kwargs):
    response = requests.request(
        method,
        API_URL + endpoint,
        timeout=(5, 180),
        **kwargs
    )
    response.raise_for_status()
    return response.json()


# Store conversation history in this browser session.
if "messages" not in st.session_state:
    st.session_state.messages = []

if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4().hex


st.title("📚 Enterprise Knowledge Assistant")
st.caption("Ask questions and manage company documents.")

chat_tab, documents_tab = st.tabs(["💬 Chat", "📁 Documents"])


# -------------------------------------------------
# CHAT TAB
# -------------------------------------------------
with chat_tab:

    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.rerun()

    # Display previous questions and answers.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

            for source in message.get("sources", []):
                label = (
                    f"{source['document']} "
                    f"— Page {source.get('page') or 'N/A'}"
                )

                with st.expander(label):
                    st.write(source.get("excerpt", ""))

    question = st.chat_input("Ask about company documents...")

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Searching documents..."):
                    result = call_api(
                        "POST",
                        "/chat",
                        json={
                            "question": question,
                            "session_id": st.session_state.session_id
                        }
                    )

                answer = result["answer"]
                sources = result.get("sources", [])

                st.write(answer)

                for source in sources:
                    label = (
                        f"{source['document']} "
                        f"— Page {source.get('page') or 'N/A'}"
                    )

                    with st.expander(label):
                        st.write(source.get("excerpt", ""))

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.RequestException as error:
                st.error(f"Chat API error: {error}")

# -------------------------------------------------
# DOCUMENTS TAB
# -------------------------------------------------
with documents_tab:

    st.subheader("Upload documents")

    uploaded_files = st.file_uploader(
        "Choose PDF or DOCX files",
        type=["pdf", "docx"],
        accept_multiple_files=True
    )

    if st.button(
        "Upload selected files",
        disabled=not uploaded_files
    ):
        files = [
            (
                "files",
                (file.name, file.getvalue())
            )
            for file in uploaded_files
        ]

        try:
            with st.spinner("Uploading documents..."):
                result = call_api(
                    "POST",
                    "/documents/upload",
                    files=files
                )

            for item in result["documents"]:
                filename = item["filename"]
                status = item["status"]

                if status == "uploaded":
                    st.success(f"{filename}: uploaded")
                elif status == "duplicate":
                    st.info(f"{filename}: already uploaded")
                else:
                    st.warning(
                        f"{filename}: {item.get('reason', status)}"
                    )

        except requests.RequestException as error:
            st.error(f"Upload failed: {error}")

    st.divider()
    st.subheader("Document management")

    if st.button("Refresh document list"):
        st.rerun()

    try:
        documents = call_api("GET", "/documents")

        if not documents:
            st.info("No documents uploaded yet.")

        for document in documents:
            document_id = document["document_id"]
            filename = document["filename"]
            status = document["status"]

            with st.expander(f"{filename} — {status}"):

                st.write(f"Document ID: {document_id}")
                st.write(f"Status: {status}")
                st.write(
                    f"Indexed chunks: {document['total_chunks']}"
                )

                if status in ("uploaded", "failed"):
                    if st.button(
                        "Ingest",
                        key=f"ingest_{document_id}"
                    ):
                        try:
                            with st.spinner("Processing document..."):
                                result = call_api(
                                    "POST",
                                    "/documents/ingest",
                                    params={"document_id": document_id}
                                )

                            st.success(
                                f"Indexed {result['total_chunks']} chunks."
                            )
                            st.rerun()

                        except requests.RequestException as error:
                            st.error(f"Ingestion failed: {error}")

                confirm = st.checkbox(
                    "Confirm deletion",
                    key=f"confirm_{document_id}"
                )

                if st.button(
                    "Delete document",
                    key=f"delete_{document_id}",
                    disabled=not confirm
                ):
                    try:
                        call_api(
                            "DELETE",
                            f"/documents/{document_id}"
                        )

                        st.rerun()

                    except requests.RequestException as error:
                        st.error(f"Deletion failed: {error}")

    except requests.RequestException as error:
        st.error(
            "Cannot load documents. "
            f"Check that FastAPI is running. Details: {error}"
        )
