# Install VoyageAI lib (run in terminal: pip install voyageai)

# Client Setup
import os
import re
from dotenv import load_dotenv
import voyageai

load_dotenv()

client = voyageai.Client()


# Chunk by section
def chunk_by_section(document_text):
    pattern = r"\n## "
    return re.split(pattern, document_text)


# Embedding Generation
def generate_embedding(text, model="voyage-3-large", input_type="query"):
    result = client.embed([text], model=model, input_type=input_type)

    return result.embeddings[0]


report_path = os.path.join(os.path.dirname(__file__), "report.md")
with open(report_path, "r", encoding="utf-8") as f:
    text = f.read()

chunks = chunk_by_section(text)

print(generate_embedding(chunks[0]))
