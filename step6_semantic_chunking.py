"""Concept: semantic chunking

split into sentences -> embed each one -> compare neighbours -> cut where the meaning changes

Step 5 splits by length. This splits by topic, so chunks can be any size.
It needs embeddings to find the topic changes, so it costs more than step 5.
"""
from dotenv import load_dotenv
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"

TESLA_TEXT = """Tesla's Q3 Results

Tesla reported record revenue of $25.2B in Q3 2024.

Model Y Performance

The Model Y became the best-selling vehicle globally, with 350,000 units sold.

Production Challenges

Supply chain issues caused a 12% increase in production costs.

This is one very long paragraph that definitely exceeds our 100 character limit and has no double newlines inside it whatsoever making it impossible to split properly."""

def print_chunks(title: str, chunks: list[str]) -> None:
  """Prints each chunk with its length"""
  print(f"\n=== {title} ===")
  for i, chunk in enumerate(chunks, 1):
    print(f"\nChunk {i} ({len(chunk)} chars)\n{chunk}")

def main():
  embedding_model = OpenAIEmbeddings(model=EMBEDDING_MODEL)

  # 1. Default settings: only cuts at the very biggest changes in meaning (top 5%)
  default_chunker = SemanticChunker(embedding_model)
  print_chunks("1. Default settings", default_chunker.split_text(TESLA_TEXT))

  # 2. Tuned for this text: one chunk per topic
  tuned_chunker = SemanticChunker(
    embedding_model,
    sentence_split_regex=r"(?<=[.?!])\s+|\n{2,}",  # also split at blank lines, so headings stand alone
    buffer_size=0,  # compare single sentences instead of blending in their neighbours
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=70  # cut at the biggest 70% of changes; lower means more chunks
  )
  print_chunks("2. Tuned settings", tuned_chunker.split_text(TESLA_TEXT))

if __name__ == "__main__":
  main()
