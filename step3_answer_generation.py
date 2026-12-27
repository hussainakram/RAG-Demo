"""Concept: answer generation

question -> retrieve chunks -> put chunks + question in a prompt -> answer

The model answers from the retrieved chunks, not from its own knowledge.
"""
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from step2_retrieval_pipeline import load_vector_store, retrieve_documents

CHAT_MODEL = "gpt-6-luna"

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the given documents.
Give a clear and helpful answer using only the information in the documents.
If you cannot find the answer in the documents, say "I don't know"."""

def generate_answer(query: str, documents: list[Document]) -> str:
  """Answers the query with the chat model, using only the given documents"""
  # 1. Join the chunks into one block of text, labelled with their source files
  context = "\n\n".join(
    f"Document {i} ({doc.metadata['source']}):\n{doc.page_content}"
    for i, doc in enumerate(documents, 1)
  )

  # 2. Build the prompt: the rules go in the system message, the data in the human message
  messages = [
    SystemMessage(content=SYSTEM_PROMPT),
    HumanMessage(content=f"Documents:\n{context}\n\nQuestion: {query}")
  ]

  # 3. Ask the model
  model = ChatOpenAI(model=CHAT_MODEL)
  return model.invoke(messages).content

def main():
  query = "How much did Microsoft pay to acquire GitHub?"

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
  main()
