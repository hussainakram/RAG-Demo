# RAG Demo: Ask Your Documents Questions

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![Chroma](https://img.shields.io/badge/Vector_store-Chroma-FF6B35)
![OpenAI](https://img.shields.io/badge/Models-OpenAI-412991)

A working Retrieval-Augmented Generation (RAG) pipeline, built one concept at a time in eleven short Python files and a notebook.

Language models don't know your private documents, and they can sound confident when they're wrong. RAG addresses both: it finds the relevant passages first, then tells the model to answer from those passages or say "I don't know".

Here is a real session, using company articles as the knowledge base:

```text
You: When was Nvidia founded?
Assistant: Nvidia was founded on April 5, 1993.

You: Who founded it?
(Searching for: Who founded Nvidia?)
Assistant: Nvidia was founded by Jensen Huang, Chris Malachowsky, and Curtis Priem.

You: What is the capital of France?
Assistant: I don't know.
```

The last answer is deliberate. The documents don't cover it, so the assistant doesn't guess.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion
        A[Documents] --> B[Split into chunks]
        B --> C[Create embeddings]
        C --> D[(Chroma vector store)]
    end
    subgraph Chat
        E[Question and history] --> F[Rewrite as a standalone question]
        F --> G[Find the 5 closest chunks]
        G --> H[Answer from those chunks only]
    end
    D --> G
```

## Engineering decisions

| Problem | Approach |
|---|---|
| **Made-up answers** | The prompt limits the model to the retrieved text and gives it a way to say "I don't know". |
| **Follow-up questions** | "Who founded it?" is a poor search query. The model rewrites it as a standalone question before searching. |
| **API rate limits** | Chunks are embedded in batches of 50, and requests that hit the limit are retried. |
| **Interrupted runs** | Each chunk has a stable ID, so a re-run skips what is already stored and paid for. |
| **Models altering source text** | When a model does the chunking, the code checks that every word is unchanged and stops if not. |

**Measured on the sample data:** 5 articles became 1,330 chunks (about 310,000 tokens), embedded in about 90 seconds. Generating an answer costs roughly $0.00013 with `gpt-6-luna` at December 2026 prices.

## Quick start

You need Python 3.12 and an [OpenAI API key](https://platform.openai.com/api-keys) with credits.

```bash
git clone https://github.com/hussainakram/RAG-Demo.git
cd RAG-Demo
python3.12 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Create a file named `.env` in the project folder. Git ignores it, so your key stays private:

```text
OPENAI_API_KEY=your-key-here
```

Build the vector store once, then start chatting:

```bash
python step1_ingestion_pipeline.py
python step4_history_aware_generation.py
```

**No API key?** Step 5 runs without one: `python step5_character_text_splitter.py`

## Learning path

Each file covers one idea and runs on its own. Steps 2 to 4 and 8 to 10 need the vector store from step 1. Step 12 also needs a free [Cohere API key](https://dashboard.cohere.com/api-keys), saved in `.env` as `COHERE_API_KEY`.

| Step | File | What you learn |
|---|---|---|
| 1 | [Ingestion](step1_ingestion_pipeline.py) | Load documents, split them and store their embeddings |
| 2 | [Retrieval](step2_retrieval_pipeline.py) | Find the passages closest in meaning to a question |
| 3 | [Answer generation](step3_answer_generation.py) | Answer from the retrieved passages only |
| 4 | [History-aware chat](step4_history_aware_generation.py) | Handle follow-up questions in a conversation |
| 5 | [Character splitting](step5_character_text_splitter.py) | Compare simple and recursive splitting |
| 6 | [Semantic chunking](step6_semantic_chunking.py) | Split where the meaning changes |
| 7 | [Agentic chunking](step7_agentic_chunking.py) | Let a model decide where to split |
| 8 | [Retrieval methods](step8_retrieval_methods.py) | Compare similarity search, a score threshold and MMR |
| 9 | [Multi-query retrieval](step9_multi_query_retrieval.py) | Reword a question several ways to find chunks one search misses |
| 10 | [Reciprocal rank fusion](step10_reciprocal_rank_fusion.py) | Combine several ranked lists so chunks found by many searches rise to the top |
| 11 | [Hybrid search](step11_hybrid_search.py) | Combine search by meaning with exact keyword matching |
| 12 | [Reranking](step12_reranker.ipynb) (notebook) | Use a second model to sort the search results by relevance |

### Which chunking method should you use?

| Method | Splits by | Extra cost | Good for |
|---|---|---|---|
| **Recursive** (step 5) | Length, keeping paragraphs together where possible | None | Most projects; start here |
| **Semantic** (step 6) | Changes in meaning | Embeds every sentence | Long text that shifts topic without clear headings |
| **Agentic** (step 7) | A model's judgment | A model call that rewrites the full text | Small, important documents with messy structure |

## Use your own documents

1. Replace the `.txt` files in `docs/` with your own, saved as UTF-8.
2. Delete the `db/schema_db` folder.
3. Run step 1 again, then step 4.

The chunks and questions are sent to OpenAI, so check your data policy before using confidential documents.

## Known limitations

This is a learning project, not a production system. Before relying on it, I would:

- **Clean the source text.** Reference lists get indexed too, and sometimes take the place of better passages in the results.
- **Add a relevance cutoff.** The chat always retrieves five chunks, even for unrelated questions. Step 8 shows how a score threshold fixes this.
- **Handle document updates.** Changing `docs/` currently means rebuilding the vector store.
- **Use the recursive splitter for ingestion.** Step 1 splits by paragraph, so a few chunks exceed the target size.
- **Measure answer quality.** A fixed set of test questions would show whether each change helps.

## Credits

The learning path and sample documents come from [rag-for-beginners](https://github.com/harishneel1/rag-for-beginners) by harishneel1. The sample documents belong to their original authors.
