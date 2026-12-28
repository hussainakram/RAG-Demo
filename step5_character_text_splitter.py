"""Concept: character text splitters

CharacterTextSplitter splits on ONE separator, then merges the pieces up to chunk_size.
RecursiveCharacterTextSplitter tries SEVERAL separators, from paragraphs down to
characters, and only moves to the next one when a piece is still too long.
"""
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

CHUNK_SIZE = 100

TESLA_TEXT = """Tesla's Q3 Results

Tesla reported record revenue of $25.2B in Q3 2024.

Model Y Performance

The Model Y became the best-selling vehicle globally, with 350,000 units sold.

Production Challenges

Supply chain issues caused a 12% increase in production costs.

This is one very long paragraph that definitely exceeds our 100 character limit and has no double newlines inside it whatsoever making it impossible to split properly."""

def print_chunks(title: str, chunks: list[str]) -> None:
  """Prints each chunk with its length, marking the ones over CHUNK_SIZE"""
  print(f"\n=== {title} ===")
  for i, chunk in enumerate(chunks, 1):
    warning = " <-- over the limit" if len(chunk) > CHUNK_SIZE else ""
    print(f"\nChunk {i} ({len(chunk)} chars){warning}\n{chunk}")

def main():
  # 1. Default separator: keeps paragraphs whole, but can't split a long one
  paragraph_splitter = CharacterTextSplitter(
    separator="\n\n",
    chunk_size=CHUNK_SIZE,
    chunk_overlap=0
  )
  print_chunks("1. CharacterTextSplitter, by paragraph", paragraph_splitter.split_text(TESLA_TEXT))

  # 2. Splitting on spaces: respects the limit, but cuts through headings and sentences
  word_splitter = CharacterTextSplitter(
    separator=" ",
    chunk_size=CHUNK_SIZE,
    chunk_overlap=0
  )
  print_chunks("2. CharacterTextSplitter, by space", word_splitter.split_text(TESLA_TEXT))

  # 3. Recursive: keeps paragraphs whole and only breaks up the one that is too long
  recursive_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", ". ", " ", ""],  # tried in this order
    chunk_size=CHUNK_SIZE,
    chunk_overlap=0
  )
  print_chunks("3. RecursiveCharacterTextSplitter", recursive_splitter.split_text(TESLA_TEXT))

if __name__ == "__main__":
  main()
