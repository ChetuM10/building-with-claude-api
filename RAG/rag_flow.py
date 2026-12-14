import math
import os
import re
from anthropic import Anthropic
from dotenv import load_dotenv
import voyageai
from collections import Counter

# Setup: load API keys from .env and create both clients
load_dotenv()
voyage_client = voyageai.Client()
claude_client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
model = "claude-haiku-5-5"


# Step 1: Split the document into chunks by markdown section (## heading)
def chunk_by_section(document_text):
    chunks = re.split(r"\n## ", document_text)
    return [chunk.strip() for chunk in chunks if chunk.strip()]


# Step 2: Turn text into an embedding vector (a list of numbers representing meaning)
def generate_embedding(chunks, model_name="voyage-3-large", input_type="query"):
    is_list = isinstance(chunks, list)
    inputs = chunks if is_list else [chunks]
    result = voyage_client.embed(
        inputs, model=model_name, input_type=input_type)
    return result.embeddings if is_list else result.embeddings[0]


# Step 3: Simple in-memory vector store to save chunks and find the closest matches
class VectorIndex:
    def __init__(self):
        self.vectors = []
        self.documents = []

    def add(self, embedding, document):
        self.vectors.append(embedding)
        self.documents.append(document)

    def _cosine_similarity(self, vec_a, vec_b):
        # Measures how similar two vectors are (1.0 = identical direction, 0.0 = unrelated)
        dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)

    def search(self, query_embedding, top_k=2):
        # Score every stored chunk against the query and return the top_k best matches
        scored = []
        for vec, doc in zip(self.vectors, self.documents):
            score = self._cosine_similarity(query_embedding, vec)
            scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]


class BM25Index:
    def __init__(self, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.documents = []
        self.doc_tokens = []
        self.doc_freqs = Counter()

    def _tokenize(self, text):
        # Keeps words and IDs like "inc-2023-q4-011" intact
        return re.findall(r"[a-z0-9_-]+", text.lower())

    def add_document(self, doc):
        tokens = self._tokenize(doc["content"])
        self.documents.append(doc)
        self.doc_tokens.append(Counter(tokens))
        for term in set(tokens):
            self.doc_freqs[term] += 1

    def search(self, query, top_k=2):
        if not self.documents:
            return []

        query_tokens = self._tokenize(query)
        total_docs = len(self.documents)
        avg_len = sum(sum(c.values()) for c in self.doc_tokens) / total_docs
        scored = []

        for doc, term_counts in zip(self.documents, self.doc_tokens):
            doc_len = sum(term_counts.values())
            score = 0.0
            for term in query_tokens:
                if term not in term_counts:
                    continue
                df = self.doc_freqs[term]
                idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1)
                tf = term_counts[term]
                score += idf * (tf * (self.k1 + 1)) / (
                    tf + self.k1 * (1 - self.b + self.b * (doc_len / avg_len))
                )
            scored.append((score, doc["content"]))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]


# Step 4: Build the index from report.md (chunk -> embed -> store)
def build_index(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_by_section(text)
    vector_index = VectorIndex()
    bm25_index = BM25Index()

    embeddings = generate_embedding(chunks, input_type="document")
    for embedding, chunk in zip(embeddings, chunks):
        vector_index.add(embedding, chunk)
        bm25_index.add_document({"content": chunk})

    return vector_index, bm25_index


# Step 5: Answer a question using RAG (embed query -> retrieve chunks -> ask Claude)
def ask_rag(question, vector_index, bm25_index, top_k=2):
    # Embed the user's question as a "query"
    query_embedding = generate_embedding(question, input_type="query")

    # Retrieve the most relevant chunks from both indexes
    vector_matches = vector_index.search(query_embedding, top_k=top_k)
    bm25_matches = bm25_index.search(question, top_k=top_k)

    # Combine both results and remove duplicates
    unique_docs = dict.fromkeys(
        doc for _, doc in vector_matches + bm25_matches)
    context = "\n\n-------\n\n".join(unique_docs)

    # Send only the relevant chunks + question to Claude
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {question}
"""
    response = claude_client.messages.create(
        model=model,
        max_tokens=1000,
        messages=[{"role": "user", "content": prompt}],
    )

    for block in response.content:
        if block.type == "text":
            return block.text
    return ""


if __name__ == "__main__":
    report_path = os.path.join(os.path.dirname(__file__), "report.md")
    print("Building vector index and bm25 index from report.md...")
    vector_index, bm25_index = build_index(report_path)

    question = "What is XDR-BioMK-v2?"
    print(f"\nQuestion: {question}")
    answer = ask_rag(question, vector_index, bm25_index)
    print(f"\nAnswer:\n{answer}")
