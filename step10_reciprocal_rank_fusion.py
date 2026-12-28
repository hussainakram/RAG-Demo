"""Concept: reciprocal rank fusion (RRF)

several ranked lists of chunks -> score each chunk by its positions -> one ranked list

Step 9 merges the chunks in the order they were found. RRF ranks them: in every list
where a chunk appears, it earns 1 / (60 + position). Chunks that several searches
agree on collect the most points and move to the top.
"""
from langchain_core.documents import Document

from step2_retrieval_pipeline import load_vector_store
from step9_multi_query_retrieval import generate_variations, search_all

RRF_K = 60  # the usual value; a higher number makes the exact position matter less

def print_title(title: str) -> None:
  """Prints a section heading"""
  print("\n" + "=" * 60)
  print(title)
  print("=" * 60)

def make_preview(doc: Document, length: int = 80) -> str:
  """Puts the start of the chunk on one line"""
  return " ".join(doc.page_content.split())[:length] + "..."

def fuse_results(results: list[list[Document]]) -> list[tuple[str, Document, float]]:
  """Combines ranked lists into one list of (name, chunk, score), best first"""
  names = {}  # chunk id -> a short name for the output, like "Chunk_1"
  chunks = {}  # chunk id -> the chunk itself
  scores = {}  # chunk id -> total points

  for query_number, documents in enumerate(results, 1):
    print(f"\nProcessing Query {query_number} results:")

    for position, doc in enumerate(documents, 1):
      # The first time we see a chunk, give it a name and a score of 0
      if doc.id not in scores:
        names[doc.id] = f"Chunk_{len(names) + 1}"
        chunks[doc.id] = doc
        scores[doc.id] = 0

      points = 1 / (RRF_K + position)
      scores[doc.id] += points

      print(f"  Position {position}: {names[doc.id]} +{points:.4f} (running total: {scores[doc.id]:.4f})")
      print(f"    Preview: {make_preview(doc)}")

  print(f"\n✅ RRF Complete! Processed {len(scores)} unique chunks from {len(results)} queries.")

  best_ids = sorted(scores, key=scores.get, reverse=True)
  return [(names[id_], chunks[id_], scores[id_]) for id_ in best_ids]

def main():
  question = "How did Nvidia's shares perform in 2026?"
  vectorstore = load_vector_store()

  # 1. Reword the question and search with every version, as in step 9
  queries = [question] + generate_variations(question)
  results = search_all(vectorstore, queries)

  print_title("QUERIES")
  for number, query in enumerate(queries, 1):
    label = " (original)" if number == 1 else ""
    print(f"Query {number}{label}: {query}")

  # 2. Score every chunk, showing the points as they add up
  print_title(f"APPLYING RECIPROCAL RANK FUSION (k={RRF_K})")
  fused = fuse_results(results)

  # 3. Show the final order
  print_title("FINAL RRF RANKING")
  print(f"\nTop {len(fused)} documents after RRF fusion:")
  for rank, (name, doc, score) in enumerate(fused, 1):
    print(f"\n🏆 RANK {rank}: {name} (RRF Score: {score:.4f})")
    print(make_preview(doc, length=200))

if __name__ == "__main__":
  main()
