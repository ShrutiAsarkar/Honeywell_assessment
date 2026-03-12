import os
import json
import pdfplumber
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
from tqdm import tqdm

# CONFIGURATION
PDF_PATH = "sample_honeywell_report.pdf"
QUERY_FILE = "queries.json"
OUTPUT_FILE = "answers.json"

CHUNK_SIZE = 300
OVERLAP = 50
TOP_K = 3

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# LOAD MODELS
print("@@"*30)
print("Loading embedding model...")
print("@@"*30)

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")

client = Groq(api_key=GROQ_API_KEY)

# PDF EXTRACTION
def extract_pdf_content(pdf_path):

    pages = []

    with pdfplumber.open(pdf_path) as pdf:

        for i, page in enumerate(pdf.pages):

            text = page.extract_text() or ""

            tables = page.extract_tables()

            table_text = ""

            for table in tables:

                for row in table:

                    row_text = " | ".join(
                        [str(cell) if cell else "" for cell in row]
                    )

                    table_text += row_text + "\n"

            combined_text = text + "\n" + table_text

            pages.append({
                "page": i + 1,
                "text": combined_text
            })

    return pages

# CHUNKING
def chunk_text(text):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + CHUNK_SIZE

        chunk_words = words[start:end]

        chunk = " ".join(chunk_words)

        chunks.append(chunk)

        start += CHUNK_SIZE - OVERLAP

    return chunks


def create_chunks(pages):

    chunks = []

    for page in pages:

        page_chunks = chunk_text(page["text"])

        for idx, chunk in enumerate(page_chunks):

            chunks.append({
                "text": chunk,
                "page": page["page"],
                "chunk_id": idx
            })

    return chunks

# EMBEDDINGS
def generate_embeddings(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(texts)

    return np.array(embeddings)

# FAISS INDEX
def build_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index


# RETRIEVAL
def retrieve_chunks(query, index, chunks):

    query_embedding = embedding_model.encode([query])

    distances, indices = index.search(
        np.array(query_embedding),
        TOP_K
    )

    retrieved = []

    for i, idx in enumerate(indices[0]):

        retrieved.append({
            "text": chunks[idx]["text"],
            "page": chunks[idx]["page"],
            "score": float(distances[0][i])
        })

    return retrieved

# GROQ LLM

def generate_answer(query, retrieved_chunks):

    context = "\n\n".join(
        [chunk["text"] for chunk in retrieved_chunks]
    )

    prompt = f"""
Answer the question ONLY using the context below.

If the answer is not present in the document respond with:
"I don’t know from the document."

Context:
{context}

Question:
{query}

Answer:
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    answer = response.choices[0].message.content.strip()

    return answer


# MAIN RAG PIPELINE

def main():

    print("Step 1: Extracting PDF content...")

    pages = extract_pdf_content(PDF_PATH)

    print(f"Total pages extracted: {len(pages)}")

    print("Step 2: Creating chunks...")

    chunks = create_chunks(pages)

    print(f"Total chunks created: {len(chunks)}")

    print("Step 3: Generating embeddings...")

    embeddings = generate_embeddings(chunks)

    print("Step 4: Building FAISS index...")

    index = build_faiss_index(embeddings)

    print("Step 5: Loading queries...")

    with open(QUERY_FILE) as f:

        queries = json.load(f)

    results = []

    print("Step 6: Processing queries...")

    for q in tqdm(queries):

        query = q["query"]

        retrieved = retrieve_chunks(query, index, chunks)

        answer = generate_answer(query, retrieved)

        results.append({
            "query": query,
            "answer": answer,
            "retrieved_chunks": [
                {
                    "page": r["page"],
                    "score": r["score"]
                }
                for r in retrieved
            ]
        })

    print("Step 7: Writing answers.json...")

    with open(OUTPUT_FILE, "w") as f:

        json.dump(results, f, indent=2)

    print("answers.json is successfully generated..")

# RUN PROGRAM

if __name__ == "__main__":
    main()
