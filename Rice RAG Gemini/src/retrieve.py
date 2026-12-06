import json
import re
import unicodedata
from pathlib import Path
from rank_bm25 import BM25Okapi

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "passages.json"

# Load passages
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    passages = json.load(file)

# Bengali and English tokenizer
def tokenize(text):
    text = unicodedata.normalize("NFKC", text.lower())

    # Keep Bengali and English words/numbers
    tokens = re.findall(
        r"[\u0980-\u09FF]+|[a-zA-Z0-9]+",
        text
    )

    return tokens


# Prepare documents for BM25
tokenized_passages = [
    tokenize(passage["text"])
    for passage in passages
]

# Build BM25 index
bm25 = BM25Okapi(tokenized_passages)


# Retrieve relevant passages
def retrieve(query, top_k=5):

    query_tokens = tokenize(query)

    if not query_tokens:
        print("Please enter a valid question.")
        return []

    scores = bm25.get_scores(query_tokens)

    # Get top K passage indexes
    ranked_indexes = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:top_k]

    results = []

    for index in ranked_indexes:

        passage = passages[index]

        result = {
            "passage_id": passage["passage_id"],
            "document_id": passage["document_id"],
            "page_number": passage["page_number"],
            "score": round(float(scores[index]), 4),
            "text": passage["text"]
        }

        results.append(result)

    return results


# Interactive question input
if __name__ == "__main__":

    print("Rice Agriculture BM25 Retriever")
    print(f"Total passages indexed: {len(passages)}")

    query = input("\nEnter your question: ")

    results = retrieve(query, top_k=5)

    print("\nTop Retrieved Passages")
    print("=" * 60)

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print(f"Passage ID: {result['passage_id']}")
        print(f"Document ID: {result['document_id']}")
        print(f"Page: {result['page_number']}")
        print(f"BM25 Score: {result['score']}")
        print(f"Text: {result['text']}")
        print("-" * 60)
