
import json
import re
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

EXTRACTED_DIR = Path("extracted")

CHUNK_VECTOR_FILE = EXTRACTED_DIR / "embeddings.npz"
CHUNK_METADATA_FILE = EXTRACTED_DIR / "embedding_metadata.json"

SENTENCE_VECTOR_FILE = EXTRACTED_DIR / "sentence_embeddings.npz"
SENTENCE_METADATA_FILE = EXTRACTED_DIR / "sentence_metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MIN_COSINE_SIMILARITY = 0.5


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)


# ==========================================
# LOAD CHUNK INDEX
# ==========================================

chunk_data = np.load(CHUNK_VECTOR_FILE)

chunk_vectors = chunk_data["embeddings"]

with open(CHUNK_METADATA_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)


# ==========================================
# LOAD SENTENCE INDEX
# ==========================================

sentence_data = np.load(SENTENCE_VECTOR_FILE)

sentence_vectors = sentence_data["embeddings"]

with open(SENTENCE_METADATA_FILE, "r", encoding="utf-8") as file:
    sentences = json.load(file)


# ==========================================
# VALIDATE DATA
# ==========================================

if len(chunk_vectors) != len(chunks):
    raise ValueError("Chunk index mismatch!")

if len(sentence_vectors) != len(sentences):
    raise ValueError("Sentence index mismatch!")

print("Model loaded successfully!")
print("Chunks:", len(chunks))
print("Sentences:", len(sentences))


# ==========================================
# TEXT NORMALIZATION
# ==========================================

def normalize_text(text):

    text = text.casefold()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s]", "", text)

    return text.strip()


# ==========================================
# EXACT SEARCH
# ==========================================

def exact_search(query):

    normalized_query = normalize_text(query)

    results = []

    for sentence in sentences:

        content = sentence["content"]

        normalized_sentence = normalize_text(content)

        if normalized_query in normalized_sentence:

            results.append({

                "filename": sentence["filename"],
                "page_number": sentence["page_number"],
                "content": content,
                "match_type": "Exact Match",
                "similarity": 1.0,
                "priority": 0

            })

    return results


# ==========================================
# SENTENCE SEMANTIC SEARCH
# ==========================================

def sentence_search(query):

    query_vector = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    similarities = np.dot(
        sentence_vectors,
        query_vector
    )

    results = []

    for index, score in enumerate(similarities):

        sentence = sentences[index]

        results.append({

            "filename": sentence["filename"],
            "page_number": sentence["page_number"],
            "content": sentence["content"],
            "match_type": "Sentence Semantic",
            "similarity": float(score),
            "priority": 1

        })

    return results


# ==========================================
# CHUNK SEMANTIC SEARCH
# ==========================================

def chunk_search(query):

    query_vector = model.encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    similarities = np.dot(
        chunk_vectors,
        query_vector
    )

    results = []

    for index, score in enumerate(similarities):

        chunk = chunks[index]

        results.append({

            "filename": chunk["filename"],
            "page_number": chunk["page_number"],
            "content": chunk["content"],
            "match_type": "Chunk Semantic",
            "similarity": float(score),
            "priority": 2

        })

    return results


# ==========================================
# DUPLICATE REMOVAL
# ==========================================

def remove_duplicates(results):

    unique_results = []

    seen_content = set()

    for result in results:

        normalized = normalize_text(result["content"])

        key = (
            result["filename"],
            result["page_number"],
            normalized
        )

        if key in seen_content:
            continue

        seen_content.add(key)

        unique_results.append(result)

    return unique_results


# ==========================================
# COSINE SIMILARITY FILTER
# ==========================================

def valid_similarity(similarity):

    return (
        similarity >= MIN_COSINE_SIMILARITY
        or similarity <= -MIN_COSINE_SIMILARITY
    )


# ==========================================
# COMBINED SEARCH
# ==========================================

def search(query):

    print("\nSearching PDFs...")

    # 1. Exact matches
    exact_results = exact_search(query)

    exact_content = {
        (
            r["filename"],
            r["page_number"],
            normalize_text(r["content"])
        )
        for r in exact_results
    }

    # 2. Sentence semantic matches
    sentence_results = sentence_search(query)

    sentence_results = [
        r for r in sentence_results
        if (
            r["filename"],
            r["page_number"],
            normalize_text(r["content"])
        ) not in exact_content
    ]

    # 3. Chunk semantic matches
    chunk_results = chunk_search(query)

    # 4. Combine results
    all_results = (
        exact_results
        + sentence_results
        + chunk_results
    )

    # 5. Remove identical content
    all_results = remove_duplicates(all_results)

    # 6. Apply similarity filter
    filtered_results = [
        r for r in all_results
        if (
            r["match_type"] == "Exact Match"
            or valid_similarity(r["similarity"])
        )
    ]

    # 7. Rank exact matches first,
    # then semantic results by highest similarity
    filtered_results.sort(
        key=lambda r: (
            r["priority"],
            -r["similarity"]
        )
    )

    return filtered_results


# ==========================================
# DISPLAY RESULTS
# ==========================================

def display_results(results):

    print("\n========== SEARCH RESULTS ==========")

    if not results:

        print("No matching results found.")
        return

    print("Total results:", len(results))

    for rank, result in enumerate(results, start=1):

        print(f"\n--- RESULT {rank} ---")

        print("PDF:", result["filename"])
        print("Page:", result["page_number"])
        print("Match type:", result["match_type"])

        if result["match_type"] == "Exact Match":

            print("Match: Exact text found")

        else:

            print(
                "Cosine similarity:",
                round(result["similarity"], 4)
            )

        print("\nContent:")
        print(result["content"])

        print("-" * 60)


# ==========================================
# MULTILINE QUERY INPUT
# ==========================================

def get_search_query():

    print("\nEnter your search query.")
    print("You can paste or type multiple lines.")
    print("Type END on a separate line when finished.")

    query_lines = []

    while True:

        try:
            line = input()

        except EOFError:
            break

        if line.strip().upper() == "END":
            break

        query_lines.append(line)

    query = " ".join(query_lines).strip()

    return query


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    while True:

        query = get_search_query()

        if query.lower() == "q":

            print("Search closed.")
            break

        if not query:

            print("Please enter a search query.")
            continue

        results = search(query)

        display_results(results)
