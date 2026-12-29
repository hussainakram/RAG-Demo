"""Concept: hybrid search

question -> search by meaning + search by keywords -> combine both rankings

Vector search understands meaning, but can miss exact names, codes and numbers.
Keyword search (BM25) finds exact words, but doesn't understand meaning.
Hybrid search runs both and merges the results with rank fusion, as in step 10.
"""
import re

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from langchain_openai import OpenAIEmbeddings

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
TOP_K = 3
VECTOR_WEIGHT = 0.7
KEYWORD_WEIGHT = 0.3

# Some sentences share words but not meaning, and others share meaning but not words
SENTENCES = [
  "Microsoft acquired GitHub for 7.5 billion dollars in 2018.",
  "Tesla Cybertruck production ramp begins in 2024.",
  "Google is a large technology company with global operations.",
  "Tesla reported strong quarterly results. Tesla continues to lead in electric vehicles. Tesla announced new manufacturing facilities.",
  "SpaceX develops Starship rockets for Mars missions.",
  "The tech giant acquired the code repository platform for software development.",
  "NVIDIA designs Starship architecture for their new GPUs.",
  "Tesla Tesla Tesla financial quarterly results improved significantly.",
  "Cybertruck reservations exceeded company expectations.",
  "Microsoft is a large technology company with global operations.",
  "Apple announced new iPhone features for developers.",
  "The apple orchard harvest was excellent this year.",
  "Python programming language is widely used in AI.",
  "The python snake can grow up to 20 feet long.",
  "Java coffee beans are imported from Indonesia.",
  "Java programming requires understanding of object-oriented concepts.",
  "Orange juice sales increased during winter months.",
  "Orange County reported new housing developments."
]

def split_into_words(text: str) -> list[str]:
  """Lowercases the text and drops punctuation, so "Tesla." matches "tesla" (keeps "7.5")"""
  return re.findall(r"\w+(?:\.\w+)*", text.lower())

def print_results(title: str, documents: list[Document]) -> None:
  """Prints the sentences a search found, best first"""
  print(f"\n{title}")
  for rank, doc in enumerate(documents, 1):
    print(f"  {rank}. {doc.page_content}")

def main():
  documents = [Document(page_content=sentence) for sentence in SENTENCES]

  # 1. Vector search: finds sentences with a similar meaning
  vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=OpenAIEmbeddings(model=EMBEDDING_MODEL),
    collection_metadata={"hnsw:space": "cosine"}
  )  # no persist_directory, so this store only exists while the script runs
  vector_retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

  # 2. Keyword search: finds sentences with the same words, and rare words count more
  bm25_retriever = BM25Retriever.from_documents(documents, preprocess_func=split_into_words)
  bm25_retriever.k = TOP_K

  def search_keywords(query: str) -> list[Document]:
    """Runs BM25, dropping results that share no words with the query"""
    # BM25 always returns TOP_K results, even when some of them don't match at all
    query_words = set(split_into_words(query))
    found = bm25_retriever.invoke(query)
    return [doc for doc in found if query_words & set(split_into_words(doc.page_content))]

  keyword_retriever = RunnableLambda(search_keywords)  # lets the hybrid search use our function

  # 3. Hybrid search: runs both and combines their rankings
  hybrid_retriever = EnsembleRetriever(
    retrievers=[vector_retriever, keyword_retriever],
    weights=[VECTOR_WEIGHT, KEYWORD_WEIGHT]
  )

  queries = [
    "GitHub acquisition",  # hybrid wins: the exact name moves the right sentence to the top
    "purchase cost 7.5 billion",  # vector and keyword search agree on the best match
    "space exploration company"  # hybrid does worse: "company" matches unrelated sentences
  ]
  for query in queries:
    print(f"\n=== {query} ===")
    print_results("Vector search (meaning)", vector_retriever.invoke(query))
    print_results("Keyword search (exact words)", keyword_retriever.invoke(query))
    print_results("Hybrid search (both)", hybrid_retriever.invoke(query))

if __name__ == "__main__":
  main()
