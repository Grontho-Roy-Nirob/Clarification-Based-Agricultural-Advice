import json
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "extracted_text.json"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "passages.json"

# Chunk settings
CHUNK_SIZE = 250
OVERLAP = 40

# Load extracted OCR text
with open(INPUT_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

passages = []

# Process each document
for document in documents:

    document_name = document["document_name"]

    # Remove .pdf extension to create document ID
    document_id = document_name.replace(".pdf", "")

    # Process each page separately
    for page in document["pages"]:

        page_number = page["page_number"]
        text = page["text"].strip()

        if not text:
            continue

        # Split text into words
        words = text.split()

        start = 0
        chunk_number = 1

        # Create chunks
        while start < len(words):

            end = start + CHUNK_SIZE
            chunk_words = words[start:end]

            chunk_text = " ".join(chunk_words)

            passage = {
                "passage_id": f"{document_id}_P{page_number}_C{chunk_number}",
                "document_id": document_id,
                "document_name": document_name,
                "page_number": page_number,
                "word_count": len(chunk_words),
                "text": chunk_text
            }

            passages.append(passage)

            # Stop if this is the last chunk
            if end >= len(words):
                break

            # Move forward with 40-word overlap
            start = end - OVERLAP
            chunk_number += 1

# Save passages into JSON
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(passages, file, ensure_ascii=False, indent=4)

print("\nChunking completed!")
print(f"Total documents: {len(documents)}")
print(f"Total passages: {len(passages)}")
print(f"Output saved at: {OUTPUT_FILE}")