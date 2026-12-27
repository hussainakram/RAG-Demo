import hashlib
import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

def load_documents(directory: str) -> list[Document]:
  """Loads documents from a directory and returns a list of documents"""
  # check if directory exists
  if not os.path.exists(directory):
    raise FileNotFoundError(f"Directory {directory} does not exist")


  loader = DirectoryLoader(
    directory,
    recursive=True,
    glob="*.txt",
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8-sig"},  # strips the BOM at the start of the files
  )

  documents = loader.load()

  if len(documents) == 0:
    raise FileNotFoundError(f"No documents found in {directory}")

  return documents

def chunk_documents(documents, chunk_size=1000, chunk_overlap=0) -> list[Document]:
  """Chunks documents into smaller chunks with overlap"""
  text_splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
  return text_splitter.split_documents(documents)

def create_vector_store(chunks, persist_directory="db/schema_db", batch_size=50):
  """Create the ChromaDB vector store, embedding only chunks that aren't stored yet"""
  # max_retries is high so a batch that hits the tokens-per-minute limit waits it out
  embedding_model = OpenAIEmbeddings(model="text-embedding-3-small", max_retries=15)

  vectorstore = Chroma(
    embedding_function=embedding_model,
    persist_directory=persist_directory,
    collection_metadata={"hnsw:space": "cosine"}
  )

  # A stable ID per chunk lets re-runs skip stored chunks and resume after a failure.
  # Delete the persist_directory folder to rebuild after changing the docs or chunking.
  ids = [
    hashlib.sha256(f"{i}|{chunk.metadata['source']}|{chunk.page_content}".encode()).hexdigest()
    for i, chunk in enumerate(chunks)
  ]
  stored = set(vectorstore.get(include=[])["ids"])
  missing = [(id_, chunk) for id_, chunk in zip(ids, chunks) if id_ not in stored]
  print(f"{len(chunks) - len(missing)} chunks already in {persist_directory}, {len(missing)} to add")

  # Small batches keep each request under the tokens-per-minute limit
  for start in range(0, len(missing), batch_size):
    batch = missing[start:start + batch_size]
    vectorstore.add_documents([chunk for _, chunk in batch], ids=[id_ for id_, _ in batch])
    print(f" Stored {start + len(batch)}/{len(missing)} chunks", flush=True)

  return vectorstore

def main():
  # 1. Load documents
  documents = load_documents("docs")
  # 2. Chunking the files
  chunks = chunk_documents(documents)
  # 3. Create vector store
  vectorstore = create_vector_store(chunks)

  # 4. Query the vector store
  query = "When was Tesla founded?"
  results = vectorstore.similarity_search(query)
  print(results)

if __name__ == "__main__":
  main()
