"""Concept: multi-query retrieval

question -> the chat model rewords it several ways -> search with each version -> combine the chunks

A single search depends on how the question is worded. Asking it in several ways
can find useful chunks that the original wording misses.
"""
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from step2_retrieval_pipeline import load_vector_store, retrieve_documents
from step3_answer_generation import CHAT_MODEL

VARIATION_COUNT = 3
TOP_K = 5

class QueryVariations(BaseModel):
  """The format the chat model must reply in"""
  queries: list[str]

def generate_variations(query: str) -> list[str]:
  """Asks the chat model to reword the query from different angles"""
  prompt = f"""Write {VARIATION_COUNT} different versions of this question to help find relevant documents.
Rephrase it or approach it from different angles, but keep the same meaning.

Question: {query}"""

  # Structured output returns a QueryVariations object, so there is no text to parse
  model = ChatOpenAI(model=CHAT_MODEL).with_structured_output(QueryVariations)
  return model.invoke(prompt).queries[:VARIATION_COUNT]

def search_all(vectorstore: Chroma, queries: list[str]) -> list[list[Document]]:
  """Searches with each query and returns one ranked list of chunks per query"""
  return [retrieve_documents(vectorstore, query, k=TOP_K) for query in queries]

def combine_results(results: list[list[Document]]) -> list[Document]:
  """Merges the lists, keeping each chunk once"""
  unique = {}
  for documents in results:
    for doc in documents:
      unique.setdefault(doc.id, doc)
  return list(unique.values())

def main():
  query = "Whats the backbone of Tesla's revenue?"
  vectorstore = load_vector_store()

  # 1. Reword the question, keeping the original as the first query
  queries = [query] + generate_variations(query)

  for query in queries:
    print(query + "\n")
  print("--------------------------------")
  # 2. Search with every version
  results = search_all(vectorstore, queries)

  # Remember which chunks we've already found, starting with the original question's
  seen_ids = [doc.id for doc in results[0]]

  for i in range(len(queries)):
    if i == 0:
      print(f"\n=== Original: {queries[i]} ===")
    else:
      print(f"\n=== Variation {i}: {queries[i]} ===")

    for doc in results[i]:
      preview = " ".join(doc.page_content.split())[:120]  # put the text on one line and shorten it

      if doc.id in seen_ids:
        print(f"  - {preview}...")
      else:
        print(f"  - [new] {preview}...")
        seen_ids.append(doc.id)

  # 3. Combine everything into one list without duplicates
  combined = combine_results(results)
  print(f"\nThe original question found {len(results[0])} chunks. All versions together found {len(combined)}.")

if __name__ == "__main__":
  main()
