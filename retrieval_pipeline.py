import os
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

# These must match the values used in ingestion_pipeline.py
PERSIST_DIRECTORY = "db/schema_db"
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-6-luna"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the given documents.
Give a clear and helpful answer using only the information in the documents.
If you cannot find the answer in the documents, say "I don't know"."""

REWRITE_PROMPT = """Rewrite the user's latest question as a standalone question that makes sense without the chat history.
Replace words like "it", "they" or "that" with what they refer to in the history.
If the question is already standalone, return it unchanged.
Return only the question. Do not answer it."""

MAX_HISTORY_MESSAGES = 10  # the last 5 questions and answers

def load_vector_store(persist_directory: str = PERSIST_DIRECTORY) -> Chroma:
  """Opens the vector store created by ingestion_pipeline.py"""
  # Chroma silently creates an empty store if the folder is missing, so check first
  if not os.path.exists(persist_directory):
    raise FileNotFoundError(f"No vector store in {persist_directory}. Run ingestion_pipeline.py first")

  vectorstore = Chroma(
    embedding_function=OpenAIEmbeddings(model=EMBEDDING_MODEL),
    persist_directory=persist_directory,
    collection_metadata={"hnsw:space": "cosine"}
  )

  if not vectorstore.get(limit=1)["ids"]:
    raise ValueError(f"Vector store in {persist_directory} is empty. Run ingestion_pipeline.py first")

  return vectorstore

def retrieve_documents(vectorstore: Chroma, query: str, k: int = 5) -> list[Document]:
  """Returns the k chunks most similar to the query"""
  retriever = vectorstore.as_retriever(search_kwargs={"k": k})
  return retriever.invoke(query)

def generate_answer(query: str, documents: list[Document]) -> str:
  """Answers the query with the chat model, using only the given documents"""
  context = "\n\n".join(
    f"Document {i} ({doc.metadata['source']}):\n{doc.page_content}"
    for i, doc in enumerate(documents, 1)
  )
  messages = [
    SystemMessage(content=SYSTEM_PROMPT),
    HumanMessage(content=f"Documents:\n{context}\n\nQuestion: {query}")
  ]

  model = ChatOpenAI(model=CHAT_MODEL)
  return model.invoke(messages).content

def rewrite_query(query: str, history: list[BaseMessage]) -> str:
  """Uses the chat history to turn a follow-up into a standalone question"""
  if not history:
    return query

  transcript = "\n".join(
    f"{'User' if isinstance(message, HumanMessage) else 'Assistant'}: {message.content}"
    for message in history[-MAX_HISTORY_MESSAGES:]
  )
  messages = [
    SystemMessage(content=REWRITE_PROMPT),
    HumanMessage(content=f"Chat history:\n{transcript}\n\nLatest question: {query}")
  ]

  model = ChatOpenAI(model=CHAT_MODEL)
  return model.invoke(messages).content.strip()

def start_chat():
  """Answers questions in a loop, remembering earlier ones for follow-ups"""
  vectorstore = load_vector_store()
  history = []

  print("Welcome to the chat! Type 'exit' to end.")
  while True:
    query = input("\nYou: ").strip()
    if not query:
      continue
    if query.lower() == "exit":
      break

    # Search with the standalone question, since "who founded it?" alone finds nothing useful
    standalone_query = rewrite_query(query, history)
    if standalone_query != query:
      print(f"(Searching for: {standalone_query})")

    relevant_docs = retrieve_documents(vectorstore, standalone_query)
    answer = generate_answer(standalone_query, relevant_docs)
    print(f"Assistant: {answer}")

    history.extend([HumanMessage(content=query), AIMessage(content=answer)])

def main():
  query = "What was first hardware product of Microsoft?"

  vectorstore = load_vector_store()
  relevant_docs = retrieve_documents(vectorstore, query)

  answer = generate_answer(query, relevant_docs)

  print(f"Question: {query}")
  print(f"\nRetrieved {len(relevant_docs)} chunks:")
  for i, doc in enumerate(relevant_docs, 1):
    preview = " ".join(doc.page_content.split())[:150]
    print(f"  {i}. {doc.metadata['source']}: {preview}...")
  print(f"\nAnswer: {answer}")

if __name__ == "__main__":
  start_chat()
