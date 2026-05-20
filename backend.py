from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader  
import google.generativeai as genai

# ---------------- CONFIG ---------------- #

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
CORS(app)

# Gemini API Key configuration
genai.configure(api_key="AIzaSyCdnJg2pG_jQzcKP8td5PE44kTlNRqO0jg")

# Embedding model
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

# ChromaDB setup
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")

# ---------------- HELPERS ---------------- #

def extract_text(file_path):
    text = ""
    if file_path.endswith(".pdf"):
        reader = PdfReader(file_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    elif file_path.endswith(".txt"):
        with open(file_path, "r", encoding="utf-8") as file:
            text = file.read()
    return text

def split_text(text, chunk_size=500):
    chunks = []
    # Strip whitespace to prevent saving empty structural spaces
    text = text.strip()
    if not text:
        return chunks
        
    for i in range(0, len(text), chunk_size):
        chunk = text[i:i + chunk_size].strip()
        if chunk:  # Only append chunks containing valid text characters
            chunks.append(chunk)
    return chunks

# ---------------- UPLOAD API ---------------- #

@app.route('/upload', methods=['POST'])
def upload_document():
    files = request.files.getlist("files")
    if not files:
        return jsonify({"error": "No files uploaded"}), 400

    for file in files:
        filename = file.filename
        if filename == "":
            continue
            
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)

        # Extract text and split into blocks
        text = extract_text(file_path)
        chunks = split_text(text)

        if not chunks:
            continue  # Avoid processing files that returned empty images/layouts

        # Generate embeddings
        embeddings = embedding_model.encode(chunks).tolist()

        # Store in ChromaDB
        for idx, chunk in enumerate(chunks):
            collection.add(
                documents=[chunk],
                embeddings=[embeddings[idx]],
                ids=[f"{filename}_{idx}_{idx}"], # Added nested ID indexing security flags
                metadatas=[{"source": filename}]
            )

    return jsonify({"message": "Documents uploaded successfully"}), 200


# ---------------- CHAT API ---------------- #

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json or {}
    question = data.get("question")

    if not question:
        return jsonify({"error": "Question missing"}), 400

    # Convert question into embedding
    question_embedding = embedding_model.encode([question]).tolist()[0]

    # Search similar chunks
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3
    )

    retrieved_docs = results.get('documents', [[]])[0]
    metadata_docs = results.get('metadatas', [[]])[0]

    if not retrieved_docs:
        return jsonify({
            "answer": "I couldn't find any relevant context in your uploaded documents.",
            "sources": []
        }), 200

    context = "\n---\n".join(retrieved_docs)

    # Clean and filter source metadata so unique files are grouped together cleanly
    unique_sources = list(set([item["source"] for item in metadata_docs if "source" in item]))

    # Prompt structure
    prompt = f"""
    Answer the question using the context below. If you cannot find the answer in the context, 
    politely state that the information isn't available in the documents.

    Context:
    {context}

    Question:
    {question}
    """

    # Upgraded Model Instance
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)

    return jsonify({
        "answer": response.text,
        "sources": unique_sources
    }), 200

if __name__ == '__main__':
    app.run(port=5000, debug=True)