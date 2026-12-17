
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Load model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Load stored embeddings
data = np.load("extracted/embeddings.npz")

document_vectors = data["embeddings"]


# Load metadata
with open(
    "extracted/embedding_metadata.json",
    "r",
    encoding="utf-8"
) as file:

    chunks = json.load(file)


def search(query, top_k=5):

    # Convert user query into vector
    query_vector = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # Calculate similarity against every chunk
    similarities = np.dot(
        document_vectors,
        query_vector
    )

    # Get indices of top matching chunks
    top_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for index in top_indices:

        results.append({
            "filename": chunks[index]["filename"],
            "page_number": chunks[index]["page_number"],
            "content": chunks[index]["content"],
            "similarity": float(similarities[index])
        })

    return results



while True:

    query = input("\nSearch topic (q to quit): ")

    if query.lower() == "q":
        break

    results = search(query)

    print("\n--- SEARCH RESULTS ---")

    for result in results:

        print("\nPDF:", result["filename"])
        print("Page:", result["page_number"])
        print("Similarity:", round(result["similarity"], 4))
        print("Content:", result["content"][:400])
        print("-" * 60)
