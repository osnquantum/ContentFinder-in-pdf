
import json
import re
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Paths
INPUT_FILE = Path("extracted/chunks.json")
OUTPUT_DIR = Path("extracted")

# Existing chunk files
CHUNK_VECTOR_FILE = OUTPUT_DIR / "embeddings.npz"
CHUNK_METADATA_FILE = OUTPUT_DIR / "embedding_metadata.json"

# New sentence files
SENTENCE_VECTOR_FILE = OUTPUT_DIR / "sentence_embeddings.npz"
SENTENCE_METADATA_FILE = OUTPUT_DIR / "sentence_metadata.json"


# Embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def split_sentences(text):
    """
    Split extracted text into individual sentences.
    """

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Split at sentence-ending punctuation
    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9(•])",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def generate_embeddings():

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Load existing chunks
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("No chunks found!")
        return

    # --------------------------------
    # 1. Generate chunk embeddings
    # --------------------------------

    chunk_texts = [
        chunk["content"]
        for chunk in chunks
    ]

    chunk_embeddings = model.encode(
        chunk_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    np.savez_compressed(
        CHUNK_VECTOR_FILE,
        embeddings=chunk_embeddings
    )

    with open(
        CHUNK_METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------
    # 2. Generate sentence index
    # --------------------------------

    sentence_records = []
    seen_sentences = set()

    sentence_id = 1

    for chunk in chunks:

        sentences = split_sentences(chunk["content"])

        for sentence in sentences:

            # Avoid duplicate sentences caused by chunk overlap
            dedup_key = (
                chunk["filename"],
                chunk["page_number"],
                sentence.casefold()
            )

            if dedup_key in seen_sentences:
                continue

            seen_sentences.add(dedup_key)

            sentence_records.append({

                "sentence_id": sentence_id,

                "filename": chunk["filename"],

                "page_number": chunk["page_number"],

                "source_chunk_id": chunk.get("chunk_id"),

                "content": sentence

            })

            sentence_id += 1

    if not sentence_records:
        print("No sentences extracted!")
        return

    # Extract sentence text
    sentence_texts = [
        record["content"]
        for record in sentence_records
    ]

    # Generate sentence embeddings
    sentence_embeddings = model.encode(
        sentence_texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # Save sentence vectors
    np.savez_compressed(
        SENTENCE_VECTOR_FILE,
        embeddings=sentence_embeddings
    )

    # Save sentence metadata
    with open(
        SENTENCE_METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            sentence_records,
            file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------
    # 3. Summary
    # --------------------------------

    print("\n========== EMBEDDING GENERATION COMPLETED ==========")

    print("\nChunk index:")
    print("Total chunks:", len(chunks))
    print("Vector dimensions:", chunk_embeddings.shape)

    print("\nSentence index:")
    print("Total sentences:", len(sentence_records))
    print("Vector dimensions:", sentence_embeddings.shape)

    print("\nGenerated files:")
    print(CHUNK_VECTOR_FILE)
    print(CHUNK_METADATA_FILE)
    print(SENTENCE_VECTOR_FILE)
    print(SENTENCE_METADATA_FILE)


if __name__ == "__main__":
    generate_embeddings()
