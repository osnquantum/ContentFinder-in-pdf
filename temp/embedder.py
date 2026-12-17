
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Paths
INPUT_FILE = Path("extracted/chunks.json")
OUTPUT_DIR = Path("extracted")

VECTOR_FILE = OUTPUT_DIR / "embeddings.npz"
METADATA_FILE = OUTPUT_DIR / "embedding_metadata.json"


# Load embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def generate_embeddings():

    # Load chunks
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No chunks found!")
        return

    # Extract text
    texts = [chunk["content"] for chunk in chunks]

    # Generate vectors
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # Save numerical vectors
    np.savez_compressed(
        VECTOR_FILE,
        embeddings=embeddings
    )

    # Save metadata separately
    with open(METADATA_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEmbedding generation completed!")

    print("Total chunks:", len(chunks))
    print("Vector dimensions:", embeddings.shape)
    print("Saved vectors:", VECTOR_FILE)
    print("Saved metadata:", METADATA_FILE)


generate_embeddings()
