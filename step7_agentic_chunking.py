"""Concept: agentic chunking

text + rules -> the chat model adds split markers -> cut the text at the markers

Step 5 splits by length and step 6 by changes in meaning. Here a chat model reads
the text and decides where to split. It's flexible, but slower and costs more, and
the result can change between runs.
"""
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()

CHAT_MODEL = "gpt-6-luna"
CHUNK_SIZE = 200  # a target for the model, not a hard limit
SPLIT_MARKER = "<<<SPLIT>>>"

TESLA_TEXT = """Tesla's Q3 Results
Tesla reported record revenue of $25.2B in Q3 2024.
The company exceeded analyst expectations by 15%.
Revenue growth was driven by strong vehicle deliveries.

Model Y Performance
The Model Y became the best-selling vehicle globally, with 350,000 units sold.
Customer satisfaction ratings reached an all-time high of 96%.
Model Y now represents 60% of Tesla's total vehicle sales.

Production Challenges
Supply chain issues caused a 12% increase in production costs.
Tesla is working to diversify its supplier base.
New manufacturing techniques are being implemented to reduce costs."""

PROMPT = f"""You are a text chunking expert. Split this text into logical chunks.

Rules:
- Each chunk should be around {CHUNK_SIZE} characters or less
- Split at natural topic boundaries
- Keep related information together
- Put "{SPLIT_MARKER}" between chunks
- Do not change, add or remove any other text
- Return only the text with the markers

Text:
"""

def chunk_text(text: str) -> list[str]:
  """Asks the chat model where to split the text, then cuts it there"""
  # 1. Ask the model to return the same text with markers added
  model = ChatOpenAI(model=CHAT_MODEL)
  marked_text = model.invoke(PROMPT + text).content

  # 2. Cut at the markers, dropping empty pieces
  chunks = [chunk.strip() for chunk in marked_text.split(SPLIT_MARKER) if chunk.strip()]

  # 3. The model rewrites the whole text, so check that it didn't change any words
  if " ".join(chunks).split() != text.split():
    raise ValueError("The model changed the text while chunking it. Try running it again")

  return chunks

def print_chunks(title: str, chunks: list[str]) -> None:
  """Prints each chunk with its length, marking the ones over CHUNK_SIZE"""
  print(f"\n=== {title} ===")
  for i, chunk in enumerate(chunks, 1):
    note = " <-- over the target" if len(chunk) > CHUNK_SIZE else ""
    print(f"\nChunk {i} ({len(chunk)} chars){note}\n{chunk}")

def main():
  print("Asking the model to chunk the text...")
  print_chunks("Agentic chunking", chunk_text(TESLA_TEXT))

if __name__ == "__main__":
  main()
