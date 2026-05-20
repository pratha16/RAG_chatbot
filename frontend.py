import streamlit as st
import requests

BACKEND_URL = "http://127.0.0.1:5000"

st.set_page_config(page_title="RAG Chatbot", layout="centered")
st.title("📄 RAG Chatbot")

# Initialize session state for chat history early
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---------------- FILE UPLOAD ---------------- #

uploaded_files = st.file_uploader(
    "Upload PDF or TXT files",
    type=["pdf", "txt"],
    accept_multiple_files=True
)

if st.button("Upload Documents"):
    if uploaded_files:
        files = []
        for file in uploaded_files:
            # Using tuple construction to build standard multi-part payload forms cleanly
            files.append(("files", (file.name, file.getvalue(), file.type)))

        with st.spinner("Uploading and processing documents..."):
            try:
                response = requests.post(f"{BACKEND_URL}/upload", files=files)
                if response.status_code == 200:
                    st.success("Documents uploaded and indexed successfully!")
                else:
                    st.error(f"Upload failed: {response.json().get('error', 'Unknown Error')}")
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to backend server. Make sure backend.py is running.")
    else:
        st.warning("Please select files before clicking upload.")

st.write("---")

# ---------------- CHAT SECTION ---------------- #

# FIX: Always display chat logs at the top BEFORE evaluating new interactive input actions
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

question = st.chat_input("Ask something about your documents")

if question:
    # Render user query into UI history frame instantly
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # Post query data downstream to backend server
    with st.spinner("Generating answer..."):
        try:
            response = requests.post(
                f"{BACKEND_URL}/chat",
                json={"question": question}
            )
            
            if response.status_code == 200:
                data = response.json()
                answer = data["answer"]
                sources = data["sources"]

                full_response = f"{answer}"
                
                # Append source tracking if logs exist
                if sources:
                    full_response += "\n\n**Sources:**\n"
                    for source in sources:
                        full_response += f"- {source}\n"

                # Render assistant message instantly and append to tracking log session state
                with st.chat_message("assistant"):
                    st.write(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            else:
                st.error("Failed to generate response from server pipeline.")
                
        except requests.exceptions.ConnectionError:
            st.error("Connection Refused. Verify your backend process loop is active on port 5000.")