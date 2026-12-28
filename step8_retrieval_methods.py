"""Concept: retrieval methods

question -> search the vector store in different ways -> compare the chunks

1. Similarity: always returns the k closest chunks, even for unrelated questions
2. Score threshold: returns only chunks that are similar enough, so possibly none
3. MMR (maximum marginal relevance): balances relevance with variety, to avoid
   returning several chunks that say the same thing
"""
from langchain_chroma import Chroma
from langchain_core.documents import Document

from step2_retrieval_pipeline import load_vector_store

TOP_K = 3

def search_by_similarity(vectorstore: Chroma, query: str) -> list[Document]:
  """Returns the k closest chunks"""
  retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})
  return retriever.invoke(query)

def search_with_threshold(vectorstore: Chroma, query: str, min_score: float = 0.3) -> list[Document]:
  """Returns up to k chunks that score at least min_score (1 is a perfect match)"""
  retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": TOP_K, "score_threshold": min_score}
  )
  return retriever.invoke(query)

def search_with_mmr(vectorstore: Chroma, query: str) -> list[Document]:
  """Returns k chunks that are relevant but different from each other"""
  retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
      "k": TOP_K,
      "fetch_k": 10,  # pick the final chunks from the 10 closest
      "lambda_mult": 0.5  # 0 = most variety, 1 = most relevance
    }
  )
  return retriever.invoke(query)

def print_results(title: str, documents: list[Document]) -> None:
  """Prints the source and a short preview of each chunk"""
  print(f"\n{title}: {len(documents)} chunks")
  for i, doc in enumerate(documents, 1):
    preview = " ".join(doc.page_content.split())[:150]
    print(f"  {i}. {doc.metadata['source']}: {preview}...")

def main():
  vectorstore = load_vector_store()

  queries = [
    "How much did Microsoft pay to acquire GitHub?",  # covered by the documents
    "How do you plant tomatoes in a garden?"  # not covered
  ]
  for query in queries:
    print(f"\n=== {query} ===")
    print_results("1. Similarity", search_by_similarity(vectorstore, query))
    print_results("2. Score threshold", search_with_threshold(vectorstore, query))
    print_results("3. MMR", search_with_mmr(vectorstore, query))

if __name__ == "__main__":
  main()
