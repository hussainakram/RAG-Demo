"""Concept: history-aware generation

follow-up + chat history -> standalone question -> retrieve chunks -> answer

Searching for "Who founded it?" finds nothing useful, because the search doesn't
know what "it" is. So the model first rewrites it, e.g. as "Who founded Nvidia?".
"""
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from step3_answer_generation import CHAT_MODEL, generate_answer
from step2_retrieval_pipeline import load_vector_store, retrieve_documents

REWRITE_PROMPT = """Rewrite the user's latest question as a standalone question that makes sense without the chat history.
Replace words like "it", "they" or "that" with what they refer to in the history.
If the question is already standalone, return it unchanged.
Return only the question. Do not answer it."""

MAX_HISTORY_MESSAGES = 10  # the last 5 questions and answers

def rewrite_query(query: str, history: list[BaseMessage]) -> str:
  """Uses the chat history to turn a follow-up into a standalone question"""
  # The first question has no history, so there is nothing to rewrite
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

    # 1. Rewrite the follow-up as a standalone question
    standalone_query = rewrite_query(query, history)
    if standalone_query != query:
      print(f"(Searching for: {standalone_query})")

    # 2. Retrieve and answer with the standalone question
    relevant_docs = retrieve_documents(vectorstore, standalone_query)
    answer = generate_answer(standalone_query, relevant_docs)
    print(f"Assistant: {answer}")

    # 3. Save this turn so the next question can refer back to it
    history.extend([HumanMessage(content=query), AIMessage(content=answer)])

if __name__ == "__main__":
  start_chat()
