# Gemini + Pinecone RAG Agent

A small, readable **Agentic RAG** (Retrieval-Augmented Generation) system you can run on a normal laptop, with no GPU and no PyTorch.

- **Google Gemini** is the LLM (`gemini-3.8-flash`) and creates the embeddings (`gemini-embedding-2`).
- **Pinecone** is the vector database. It also hosts the keyword model (`pinecone-sparse-english-v0`) and the reranking model (`bge-reranker-v2-m3`).
- **Hybrid search**: keyword search and meaning-based (semantic) search run side by side, their results are merged with **Reciprocal Rank Fusion**, and a reranker picks the best passages.
- **Docling** converts documents (PDF, DOCX, PPTX, XLSX, HTML, Markdown) and splits them into chunks. It runs CPU-only.
- **Pydantic AI** is the agent framework: it handles tool calling, streaming and conversation memory.
- **Rich** draws the chat interface in the terminal.

You can read the whole codebase in an afternoon, which is the point: every file is short, has type hints, and is commented to explain *why* as well as *what*.

---

## Table of contents

1. [What you will learn](#1-what-you-will-learn)
2. [The big picture](#2-the-big-picture)
3. [Core concepts](#3-core-concepts-read-this-first)
4. [Quick start](#4-quick-start)
5. [Project structure](#5-project-structure)
6. [Code walkthrough: ingestion](#6-code-walkthrough-ingestion)
7. [Code walkthrough: answering a question](#7-code-walkthrough-answering-a-question)
8. [Configuration reference](#8-configuration-reference)
9. [Design decisions and trade-offs](#9-design-decisions-and-trade-offs)
10. [Testing](#10-testing)
11. [Troubleshooting](#11-troubleshooting)
12. [Exercises](#12-exercises)
13. [Glossary](#13-glossary)

---

## 1. What you will learn

By the end you should be able to explain and change each of these:

| Topic | Where in the code |
|---|---|
| Converting messy documents into clean, structured text | `src/ingestion/chunker.py` |
| Chunking documents along their structure, with token limits | `src/ingestion/chunker.py` |
| What embeddings are, and why queries and documents are embedded differently | `src/embeddings.py` |
| Storing and searching vectors in a managed vector database | `src/vector_store.py` |
| Dense (meaning) vs sparse (keyword) vectors | `src/vector_store.py`, `src/embeddings.py` |
| **Hybrid search** and merging result lists with **Reciprocal Rank Fusion** | `src/tools.py` |
| **Two-stage retrieval**: fast candidate search, then accurate reranking | `src/tools.py` |
| Giving an LLM a *tool* and letting it decide when to use it (agentic RAG) | `src/agent.py` |
| Streaming tokens and tool calls to a user interface | `src/cli.py` |
| Testing AI code **without** calling paid APIs | `tests/` |

---

## 2. The big picture

A RAG system has two separate flows. **Ingestion** runs once, or whenever your documents change. **Querying** runs on every question.

```mermaid
flowchart LR
    subgraph Ingestion["① Ingestion (offline)"]
        A[documents/*.pdf, .md, .docx...] --> B[Docling<br/>convert]
        B --> C[HybridChunker<br/>split into chunks]
        C --> D[Gemini<br/>dense embeddings]
        C --> SP[Pinecone sparse model<br/>keyword vectors]
        D --> E[(Pinecone<br/>dense index)]
        SP --> ES[(Pinecone<br/>sparse index)]
    end

    subgraph Query["② Query (every question)"]
        Q[User question] --> AG[Pydantic AI agent<br/>+ Gemini LLM]
        AG -- "decides to call<br/>search_knowledge_base" --> SQ[Sparse-encode<br/>query]
        AG --> EQ[Gemini<br/>embed query]
        SQ --> K1[Keyword search<br/>top 20]
        EQ --> S1[Semantic search<br/>top 20]
        K1 --> RRF[Reciprocal Rank<br/>Fusion merge]
        S1 --> RRF
        RRF --> S2[Pinecone rerank<br/>keep best 5]
        S2 -- passages + sources --> AG
        AG --> R[Answer with citations]
    end

    E -.-> S1
    ES -.-> K1
```

**In words:**

1. **Ingestion:**
   - Docling reads each file and turns it into a structured document.
   - The chunker splits that document into pieces of about 512 tokens each.
   - Each piece gets **two** vectors:
     - a *dense* vector from Gemini (768 numbers that capture its meaning),
     - a *sparse* vector from Pinecone's keyword model (weights for the important words it contains).
   - Each vector goes into its own Pinecone index, together with the chunk's text and source.
2. **Query:**
   - The user asks a question, and the Gemini LLM decides whether it needs to search.
   - If it does, it calls our tool. The tool runs two searches at the same time: **keyword** (the 20 chunks sharing the most important words) and **semantic** (the 20 chunks closest in meaning).
   - **Reciprocal Rank Fusion** merges the two lists. Chunks that both searches found rise to the top.
   - A *reranker* model then reads the question together with each candidate and keeps the 5 best.
   - Those passages go back to the LLM, which writes an answer that cites its sources.

---

## 3. Core concepts (read this first)

### 3.1 Why RAG?

LLMs only know what was in their training data. They don't know your company's handbook, last week's meeting notes, or a client contract. You *could* paste every document into the prompt, but:

- it's expensive (you pay per token on every question),
- it's slow,
- models get worse at finding facts in very long prompts,
- and eventually it won't fit.

RAG solves this by **retrieving only the few passages that are relevant** and giving just those to the LLM. The LLM then *grounds* its answer in real text instead of guessing.

### 3.2 Embeddings

An **embedding model** turns text into a vector, a list of numbers, so that texts with similar *meaning* end up close together, even when they use different words:

```
"How much vacation do I get?"   → [0.12, -0.40, 0.88, ...]  ┐ close together
"Unlimited PTO policy, 15 days" → [0.10, -0.38, 0.91, ...]  ┘
"Q4 revenue was $2.1M"          → [-0.70, 0.22, 0.05, ...]    far away
```

"Close" is measured with **cosine similarity**, which compares the angle between two vectors: 1.0 means the same direction and 0 means unrelated.

**Asymmetric retrieval.** A question ("who is our CTO?") and the passage that answers it ("Sarah Chen, CTO, leads engineering…") look very different. Good embedding models let you say *which side* a text is on. With `gemini-embedding-2`, you add that hint as a prefix inside the text:

```python
# src/embeddings.py
query:    "task: search result | query: who is our CTO?"
document: "title: Team Handbook | text: Sarah Chen, CTO, leads..."
```

> The older `gemini-embedding-001` model uses a `task_type="RETRIEVAL_QUERY"` / `"RETRIEVAL_DOCUMENT"` config field instead. `GeminiEmbedder` supports both, so you can compare them (see the exercises).

**Dimensions.** `gemini-embedding-2` gives 3072 numbers by default. We ask for **768** (`output_dimensionality`), which takes 4× less storage and is faster, for a small loss in quality. Pinecone's index dimension *must* match this number.

### 3.3 Vector databases

A **vector database** stores millions of vectors and quickly finds the *k* nearest ones to a query vector. It uses approximate nearest-neighbour indexes, so it doesn't have to compare against every vector. We use **Pinecone Serverless**: there are no servers to run, and the free tier is enough for this project.

Pinecone terms you'll see in the code:

| Term | Meaning |
|---|---|
| **Index** | A collection of vectors of one kind. We have two: `rag-agent` (dense, 768-dim, cosine) and `rag-agent-sparse` (sparse, dotproduct). |
| **Namespace** | A partition inside an index. Ours is `documents`. Useful for separating tenants or datasets. |
| **Record** | `id` + `values` (the vector) + `metadata` (any JSON-like fields). |
| **Metadata** | We store the chunk `text`, `title`, `source`, `headings`, etc. here, so search results are self-contained. |

### 3.4 Chunking

We don't embed whole documents. A 20-page PDF squeezed into one vector would be a blurry average of everything in it. Instead, we split documents into **chunks**.

- **Too big:** the vector is vague, and you waste LLM context on irrelevant text.
- **Too small:** each chunk loses its context ("It increased 40%." Increased *what*?).

Docling's **HybridChunker** gets the balance right in two ways:

1. It splits along the document's *structure* (sections, paragraphs, tables, lists) rather than every N characters.
2. It makes sure no chunk is over `max_tokens`, and merges small neighbouring pieces that share a heading.
3. `contextualize()` **adds the heading path to the start of each chunk**. That way a chunk saying "15-day minimum" is embedded together with "Benefits > Time Off". This single trick improves retrieval a lot.

### 3.5 Keyword vs semantic search: dense and sparse vectors

There are two ways to find a chunk, and each has a blind spot:

| | Keyword search (sparse vectors) | Semantic search (dense vectors) |
|---|---|---|
| Produced by | Pinecone `pinecone-sparse-english-v0` | Gemini `gemini-embedding-2` |
| Looks like | A few dozen `(token_id, weight)` pairs; every other position is zero | 768 numbers, all non-zero |
| Finds | "ConversePro" ↔ "ConversePro", "INV-2041" ↔ "INV-2041" | "vacation policy" ↔ "time off, PTO" |
| Misses | Synonyms and paraphrases | Sometimes blurs exact codes and rare names |
| Cost per query | One cheap call to Pinecone | One Gemini embedding call |
| Pinecone index | `rag-agent-sparse` (dotproduct) | `rag-agent` (cosine) |

The sparse model is a *learned* version of classic BM25 keyword scoring: it gives each word in a text a weight for how important that word is. Each chunk is written to **both** indexes, with the same id and metadata, which is the layout Pinecone recommends for hybrid search. The shared id is what lets us recognise "this keyword hit and that semantic hit are the same chunk".

### 3.6 Hybrid search: run both, merge with Reciprocal Rank Fusion

Since each search has a blind spot, **hybrid search runs both on every question and merges the results**, so each covers the other's weakness. The two searches run at the same time (`asyncio.gather`), so hybrid takes about as long as the slower of the two, not the sum.

Now we have two top-20 lists. How do we merge them? Their scores **can't be compared**: a keyword dotproduct can be any size, while cosine similarity is about 0–1. **Reciprocal Rank Fusion (RRF)** solves this by ignoring the scores and using only each chunk's **rank** (position):

```
RRF(chunk) = Σ  1 / (k + rank)        summed over every list the chunk appears in; k = 60
```

A worked example:

| Chunk | Keyword rank | Semantic rank | RRF score |
|---|---|---|---|
| A | 1 | not found | 1/61 = 0.0164 |
| C | 3 | 2 | 1/63 + 1/62 = **0.0320** |
| D | not found | 1 | 1/61 = 0.0164 |

Chunk C wasn't first in either list, but **both searches agreed** it was relevant, so it wins. This is the same algorithm the original MongoDB version of this project used (`reciprocal_rank_fusion` in `src/tools.py`). The constant `k=60` comes from the paper that introduced RRF (Cormack et al., 2009). A larger `k` shrinks the gap between rank 1 and rank 10.

Real examples from the sample documents:
- **"What was decided about the ConversePro launch?"** Keyword search nails the exact product name. Semantic search also finds launch and roadmap discussions. Chunks found by both rise to the top.
- **"How do we look after new employees?"** The answer is in the handbook's "Mentor Program" and "Your first week" sections, which share few words with the question. Semantic search finds them; keyword search contributes little, and that's fine.

#### Other search modes (for comparison)

The agent's tool takes a `search_type` argument. `"hybrid"` is the default; the others exist so you can compare designs (Exercise 1):

| `search_type` | What it does |
|---|---|
| `"hybrid"` *(default)* | Keyword + semantic at the same time, merged with RRF, then reranked |
| `"fallback"` | Keyword search first. Only if its best rerank score is below `RELEVANCE_THRESHOLD` (default 0.5) does semantic search run. Saves the Gemini call when keywords are enough, but never combines the two |
| `"keyword"` | Keyword search only |
| `"semantic"` | Semantic search only |

The CLI prints which search produced the results on every turn (`✓ Found 5 relevant chunks via hybrid search`).

### 3.7 Reranking: bi-encoder → cross-encoder

RRF gives us a good *candidate* list (up to 40 chunks, fewer when the two searches overlap). The reranker then picks the best few precisely.

| | Stage 1: hybrid search + RRF | Stage 2: reranking |
|---|---|---|
| Model type | Sparse vectors / **bi-encoder** (embeddings) | **Cross-encoder** (`bge-reranker-v2-m3`) |
| How it works | Query and document are encoded **separately**, then compared | The model reads query **and** document **together** and outputs a 0–1 relevance score |
| Speed | Very fast. Document vectors are computed once, ahead of time | Slow. Must run once per (query, document) pair |
| Accuracy | Good at "shares these words" / "roughly about this topic" | Much better at "actually answers this question" |
| Our setting | `RETRIEVAL_CANDIDATES=20` from *each* search | Keep `DEFAULT_MATCH_COUNT=5` |

We get **the recall of a fast search and the precision of a slow model**. Hybrid search casts a wide net cheaply, and the reranker picks the best fish. The keyword model and the reranker both run on Pinecone's servers (`pc.inference.embed` / `pc.inference.rerank`), so they need no extra install and no GPU.

### 3.8 Agentic RAG

In *classic* RAG, every message triggers a search. In **agentic RAG**, the LLM gets a **tool** and decides for itself:

- "hi!" → no search, just reply.
- "What's our revenue goal?" → call `search_knowledge_base("revenue goal 2025")`.
- The results aren't good enough? → search again with a better query.

Pydantic AI turns a normal Python function into a tool. It uses the function's **name, docstring and type hints** to build the schema that the LLM sees, so those docstrings are effectively part of the prompt. Write them carefully.

---

## 4. Quick start

### 4.1 Prerequisites

| Need | How to get it |
|---|---|
| Python 3.11+ | `uv` installs it for you if it's missing |
| **uv** (package manager) | `curl -LsSf https://astral.sh/uv/install.sh \| sh` (Windows: `powershell -c "irm https://astral.sh/uv/install.ps1 \| iex"`) |
| **Gemini API key** | <https://aistudio.google.com/apikey>. Free tier available |
| **Pinecone API key** | <https://app.pinecone.io>, then **API Keys**. The free Starter plan is enough |

No GPU, CUDA, Docker or database server is required.

### 4.2 Install

```bash
git clone <this-repo-url>
cd <repo-folder>
uv sync            # creates .venv and installs pinned versions from uv.lock
```

The install is roughly 370 MB and contains **no PyTorch**. You can check with `uv pip list | grep -i torch`, which should print nothing.

### 4.3 Configure

```bash
cp .env.example .env
# then edit .env and set GEMINI_API_KEY and PINECONE_API_KEY
```

Check that everything works:

```bash
uv run python -m src.check_config
```

```
1. Settings
  ✓ GEMINI_API_KEY   AIza...x9Q2
  ✓ PINECONE_API_KEY pcsk...3f1a
2. Gemini
  ✓ LLM gemini-3.8-flash replied: 'OK'
  ✓ Embeddings gemini-embedding-2: 768 dimensions
3. Pinecone
  ✓ Index 'rag-agent' not created yet (ingestion will create it)
  ✓ Index 'rag-agent-sparse' not created yet (ingestion will create it)
  ✓ Sparse model pinecone-sparse-english-v0: 2 non-zero terms

ALL CHECKS PASSED
```

### 4.4 Ingest the sample documents

The `documents/` folder holds a fictional company ("NeuralFlow AI"): a handbook, goals, a playbook, meeting notes, business reviews and an architecture guide.

```bash
uv run python -m src.ingestion.ingest
```

```
Found 9 files in /.../documents
[1/9] client-review-globalfinance.pdf ... 4 chunks in 1.9s
[2/9] company-overview.md ... 8 chunks in 1.1s
...
Done: 9/9 files, 91 chunks stored.
```

The first run **creates both Pinecone indexes for you** (dense and sparse), which takes about 10–30 seconds.

Other options:
- Re-run the command any time. Each file's old chunks are replaced, never duplicated.
- `--clean` wipes the namespace first.
- `-d path/to/folder` ingests your own documents.

### 4.5 Chat

```bash
uv run python -m src.cli
```

```
You: What is NeuralFlow's revenue goal for 2025?
  → search_knowledge_base query='NeuralFlow revenue goal 2025' type=hybrid match_count=5
  ✓ Found 5 relevant chunks via hybrid search:
Assistant: NeuralFlow AI's primary objective is to reach $12M in annual recurring
revenue by the end of 2025 (Source: NeuralFlow AI - Mission and Goals). ...
```

Try these too:
- "hello!" (no search should happen)
- "What is the PTO policy?"
- "What was decided about the ConversePro launch?"
- "Summarize the GlobalFinance client review"
- "What's the weather?" (it should say it doesn't know)

Type `clear` to reset the conversation and `exit` to quit.

---

## 5. Project structure

```
.
├── src/
│   ├── settings.py         # ALL configuration (typed, loaded from .env)
│   ├── providers.py        # builds Gemini clients (LLM for Pydantic AI, raw genai client)
│   ├── embeddings.py       # GeminiEmbedder: query vs document embeddings, batching, retries
│   ├── vector_store.py     # PineconeStore: dense + sparse indexes, sparse encoding, rerank
│   ├── dependencies.py     # AgentDependencies + create_dependencies() (open once, close always)
│   ├── tools.py            # search_documents(): keyword + semantic → RRF → rerank
│   ├── prompts.py          # the system prompt
│   ├── agent.py            # Pydantic AI agent with the search_knowledge_base tool
│   ├── cli.py              # streaming terminal chat
│   ├── check_config.py     # sanity check for .env and API access
│   └── ingestion/
│       ├── chunker.py      # Docling converter (CPU-only) + HybridChunker
│       └── ingest.py       # pipeline: find files → convert → chunk → dense + sparse → upsert
├── tests/                  # offline tests (fakes instead of real APIs)
├── documents/              # sample knowledge base
├── .env.example            # copy to .env
└── pyproject.toml          # dependencies
```

**Layering rule:** each file depends only on files *above* it in this list. For example, `vector_store.py` knows nothing about agents, and `agent.py` knows nothing about Pinecone. That's why you could swap Pinecone for another vector DB by rewriting one file.

---

## 6. Code walkthrough: ingestion

Entry point: `src/ingestion/ingest.py` → `run_ingestion()`.

### Step 1: find files
`find_documents()` recursively lists files whose extension is in `SUPPORTED_EXTENSIONS`.

### Step 2: convert with Docling (`chunker.py`)

```python
DocumentConverter(
    allowed_formats=[...],
    format_options={
        InputFormat.PDF: PdfFormatOption(
            pipeline_cls=NativePdfPipeline,          # ← no neural networks
            pipeline_options=NativePdfPipelineOptions(),
        )
    },
)
```

The result is a `DoclingDocument`, which is a tree of headings, paragraphs, tables and lists. Docling is synchronous and CPU-heavy, so `ingest.py` runs it with `asyncio.to_thread(...)` to keep the event loop free.

### Step 3: chunk

```python
tokenizer = OpenAITokenizer(tokenizer=tiktoken.get_encoding("cl100k_base"), max_tokens=512)
chunker   = HybridChunker(tokenizer=tokenizer, merge_peers=True)
for raw in chunker.chunk(dl_doc=document):
    text = chunker.contextualize(chunk=raw)   # "Section > Subsection\n<chunk text>"
```

We count tokens with **tiktoken**, a tiny library with no model download. It's not Gemini's exact tokenizer, but it's a close approximation, and Gemini embeddings accept up to 8k tokens, so a 512-token target leaves plenty of headroom.

### Step 4: create dense and sparse vectors (`embeddings.py`, `vector_store.py`)

Both kinds of vectors are computed at the same time with `asyncio.gather`:

```python
vectors, sparse_vectors = await asyncio.gather(
    embedder.embed_documents(texts, [title] * len(texts)),   # Gemini → meaning
    store.encode_sparse(texts, input_type="passage"),        # Pinecone → keywords
)
```

`encode_sparse()` calls Pinecone's hosted `pinecone-sparse-english-v0` model in batches of 96 (the model's limit) and returns `SparseVector(indices=[...], values=[...])`: only the important words, as token ids with weights.

`embed_documents()` sends chunks to Gemini in batches of `EMBEDDING_BATCH_SIZE`. Two details are worth noticing:

```python
contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
```

1. **Each text is wrapped in its own `Content`.** If you pass `gemini-embedding-2` a plain list of strings, it returns *one combined* embedding for all of them. That bug is easy to miss: nothing errors, the vectors are just wrong. `_embed()` also checks that it got back exactly as many vectors as it sent.
2. **HTTP 429 (rate limit) is retried with exponential backoff** (2s, 4s, 8s…). Free tiers have rate limits, and a robust pipeline expects them.

### Step 5: store in Pinecone (`vector_store.py`)

```python
VectorRecord(
    id=f"{document_id}#{chunk.index:04d}",   # e.g. "team-handbook-md#0003"
    values=vector,                           # → dense index
    sparse=sparse,                           # → sparse index
    metadata={"document_id": ..., "title": ..., "source": ..., "headings": [...], "text": chunk.text, ...},
)
```

`upsert()` writes the dense vector to `rag-agent` and the sparse vector to `rag-agent-sparse`, **with the same id and metadata**. Either search can then find the chunk, and both return the same id and text.

- **Stable IDs:** the same file always gets the same IDs, so re-ingesting it *overwrites* the old records instead of duplicating them.
- **Delete before upsert:** if a file got shorter (10 chunks → 7), chunks 8–10 would otherwise stay behind as stale data. `delete_document()` removes everything with that `document_id` from both indexes first.
- **Text in metadata:** search results then include the text directly, so we don't need a second database.

---

## 7. Code walkthrough: answering a question

### Step 1: the CLI starts (`cli.py`)

```python
settings = get_settings()
agent = create_agent(settings)
async with create_dependencies(settings) as deps:   # opens Pinecone ONCE
    ...chat loop...                                  # closes it on exit, even after errors
```

### Step 2: the agent decides (`agent.py`)

```python
agent = Agent(get_llm_model(settings), deps_type=AgentDependencies, instructions=MAIN_SYSTEM_PROMPT)
agent.tool(search_knowledge_base)
```

The LLM sees the tool's name, docstring and parameters (`query: str, match_count: int = 5, search_type: "hybrid" | "fallback" | "keyword" | "semantic" = "hybrid"`). Because `search_type` is a `Literal`, the LLM is told exactly which values are allowed. If it decides to search, Pydantic AI calls our function and passes `ctx.deps`, the object holding the embedder and the store. **Credentials never go through the LLM.**

### Step 3: retrieve (`tools.py`)

```python
# Stage 1 (recall): both searches run concurrently, then RRF merges them
keyword, semantic = await asyncio.gather(
    keyword_search(deps, query, top_k=20),    # sparse encode → sparse index
    semantic_search(deps, query, top_k=20),   # Gemini embed → dense index
)
candidates = reciprocal_rank_fusion([keyword, semantic], k=60)

# Stage 2 (precision)
ranked = await deps.store.rerank(query, candidates, top_n=match_count)
```

`asyncio.gather` matters here: both searches wait on the network, so running them together takes about as long as the slower one instead of the sum of both.

Each result records `found_by` (`"hybrid"`, `"keyword"` or `"semantic"`). `format_results_for_llm()` puts that in its first line, which is what the CLI prints after each search.

### Step 4: format for the LLM

`format_results_for_llm()` numbers each passage and labels it with its source, so the model can cite it:

```
[1] Source: NeuralFlow AI - Mission and Goals (mission-and-goals.md) | relevance: 0.97
Company Goals 2024-2025 > Revenue & Growth
**Primary Objective**: Achieve $12M in annual recurring revenue by end of 2025 ...
```

### Step 5: stream the answer (`cli.py → run_turn`)

`agent.iter()` lets us watch the agent loop node by node:
- `ModelRequestNode`: the LLM is generating, so we print text deltas as they arrive.
- `CallToolsNode`: the LLM requested a tool, so we print the tool name and query.

At the end, `run.result.all_messages()` becomes the `history` for the next turn. That's how the agent remembers the conversation.

---

## 8. Configuration reference

All settings live in `src/settings.py` and can be overridden in `.env`. Names are case-insensitive.

| Variable | Default | What it does |
|---|---|---|
| `GEMINI_API_KEY` | *required* | Google AI Studio key |
| `PINECONE_API_KEY` | *required* | Pinecone key |
| `LLM_MODEL` | `gemini-3.8-flash` | Chat model. Try `gemini-3.5-flash-lite` for cheaper and faster |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | Or `gemini-embedding-001` (uses `task_type`) |
| `EMBEDDING_DIMENSION` | `768` | 128–3072. **Must match the index.** Changing it means deleting the index (Pinecone console) and re-ingesting |
| `EMBEDDING_BATCH_SIZE` | `50` | Chunks per embedding request |
| `PINECONE_INDEX_NAME` | `rag-agent` | Dense index. Created automatically on first ingest |
| `PINECONE_SPARSE_INDEX_NAME` | `rag-agent-sparse` | Sparse (keyword) index. Created automatically on first ingest |
| `PINECONE_NAMESPACE` | `documents` | Partition inside both indexes |
| `PINECONE_CLOUD` / `PINECONE_REGION` | `aws` / `us-east-1` | Where the serverless indexes live. The free plan supports `aws/us-east-1` |
| `SPARSE_MODEL` | `pinecone-sparse-english-v0` | Pinecone-hosted keyword model |
| `RERANK_MODEL` | `bge-reranker-v2-m3` | Also: `cohere-rerank-3.5`, `pinecone-rerank-v0` |
| `RETRIEVAL_CANDIDATES` | `20` | How many chunks *each* search fetches before reranking |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `RELEVANCE_THRESHOLD` | `0.5` | `"fallback"` mode only: keyword results are used if the best rerank score (0–1) reaches this; otherwise semantic search runs |
| `DEFAULT_MATCH_COUNT` | `5` | Stage 2 results when the agent doesn't specify |
| `MAX_MATCH_COUNT` | `15` | Upper limit the agent can request |
| `CHUNK_MAX_TOKENS` | `512` | Chunk size. Re-ingest with `--clean` after changing it |

Model names change over time. If one is retired, check <https://ai.google.dev/gemini-api/docs/models> and update `.env`. No code changes are needed.

---

## 9. Design decisions and trade-offs

Real engineering is about trade-offs. Here are the ones made in this repo and what each one costs.

### 9.1 CPU-only Docling (no PyTorch)
The standard `docling` package installs **PyTorch** (gigabytes) to run its layout-analysis, table-structure and OCR neural networks. We instead install **`docling-slim`** with only the format extras we need:

```toml
"docling-slim[format-markdown,format-docx,format-html,format-pptx,format-xlsx,format-pdf]"
"docling-core[chunking-openai]"   # HybridChunker + tiktoken, no HuggingFace transformers
```

PDFs go through `NativePdfPipeline`, which reads the text already embedded in the PDF.

| You gain | You lose |
|---|---|
| ~370 MB install, works on any laptop / CI runner | **Scanned PDFs (images of text) produce no text.** That needs OCR |
| Fast: a page converts in milliseconds | PDF headings and tables aren't detected; text arrives as plain paragraphs |
| No model downloads, works offline | Reading order in multi-column PDFs may be imperfect |

DOCX, PPTX, XLSX, HTML and Markdown keep their **full structure**: headings and tables come from the file format itself, so no model is needed. If you need high-quality PDF parsing later, install the full `docling` package and remove the `NativePdfPipeline` option. Nothing else changes.

### 9.2 Audio is not supported
Transcribing audio locally needs Whisper (PyTorch). It was removed to keep the install small. See Exercise 7 for a way to add it back *without* PyTorch.

### 9.3 Hybrid search with two indexes + RRF + reranker

Pinecone offers two ways to do hybrid search:
- **one "hybrid" index** that stores dense and sparse values on the same record and blends them with a weight (`alpha`) at query time, or
- **two separate indexes** whose results you merge yourself.

We use **two indexes**, which is the approach Pinecone recommends.

| You gain | You pay |
|---|---|
| Each search can be run, inspected and tuned on its own (`search_type="keyword"` / `"semantic"`) | Two indexes to create, fill and keep in sync (same ids, deleted together) |
| RRF needs no weight tuning: it only uses ranks | Metadata (including chunk text) is stored twice |
| The dense index keeps the cosine metric; only the sparse index needs dotproduct | Every question pays for both searches (one Gemini embedding + one sparse encoding) |

**Hybrid vs fallback.** The `"fallback"` mode skips the Gemini call when keyword hits are good enough, which is cheaper, but it never combines the two searches, and it depends on a threshold you have to tune. Hybrid is the default because it's more robust: it never has to guess which search is right.

### 9.4 Chunk text stored in Pinecone metadata
One system instead of two (vector DB + document DB). The cost: Pinecone limits metadata to 40 KB per record, which is fine for 512-token chunks, and there's no separate "documents" table for listing or editing source files.

### 9.5 768 dimensions
A good balance of quality, storage and speed. 3072 is somewhat more accurate but uses 4× the storage. Try it yourself in Exercise 3.

### 9.6 Dependencies are created once
`create_dependencies()` opens the Pinecone connection once per session and **always** closes it (it's an `async with` context manager). A common beginner mistake is to open a new database connection inside the tool on every call. That's slow, and it leaks connections whenever an exception skips the cleanup.

### 9.7 Everything async
Network calls (Gemini, Pinecone) use `await`, so the program never blocks while waiting. CPU-bound Docling work runs in a thread via `asyncio.to_thread`.

---

## 10. Testing

```bash
uv run pytest -v
```

**All tests run offline.** They need no API keys, cost nothing, and run in seconds. That's possible because of two techniques:

1. **Fakes:** `tests/conftest.py` defines `FakeEmbedder` and `FakeStore`, which have the same methods as the real classes but return canned data. Because the code depends on *behaviour* (`embed_query`, `query`, `rerank`) rather than on Pinecone itself, the fakes slot right in.
2. **`TestModel`:** Pydantic AI's built-in fake LLM. It calls every tool and then returns a summary, so `tests/test_agent.py` can check the agent wiring without calling Gemini.

| Test file | What it checks |
|---|---|
| `test_chunker.py` | Real Docling conversion of the sample docs, token limits, headings kept, **no torch installed** |
| `test_embeddings.py` | Query/document prefixes, one `Content` per text, batching, 429 retry |
| `test_tools.py` | RRF maths, hybrid runs both searches and favours overlap, fallback mode, single searches, `match_count` cap |
| `test_ingest.py` | Stable IDs, title extraction, record metadata + sparse vectors |
| `test_agent.py` | The agent calls the tool, and the CLI streaming loop keeps history |

Lint and format with:

```bash
uv run ruff check src tests && uv run ruff format src tests
```

---

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Could not load settings: ... gemini_api_key Field required` | No `.env` file, or the key name is wrong. `cp .env.example .env` and fill it in |
| `Pinecone index 'rag-agent' not found` (or `rag-agent-sparse`) when chatting | Run ingestion first. It creates both indexes |
| Keyword search returns nothing for a query | The query had no words the sparse model recognises (e.g. only stop-words). Hybrid mode still returns the semantic results |
| `Index has dimension 3072, but EMBEDDING_DIMENSION is 768` | You changed the dimension. Delete the index in the Pinecone console (or change the index name), then re-ingest |
| `429 RESOURCE_EXHAUSTED` from Gemini | Free-tier rate limit. The embedder retries automatically. If it still fails, lower `EMBEDDING_BATCH_SIZE` or wait a minute |
| Agent says "no information found" right after ingesting | Pinecone is *eventually consistent*. Wait a few seconds and ask again |
| A PDF ingests with `0 chunks` / "no text extracted" | It's a scanned PDF (images only). See §9.1 |
| `404 ... model not found` | The model name was retired. Update `LLM_MODEL` / `EMBEDDING_MODEL` in `.env` |
| A `.docx` file fails to convert | Check it really is a Word file: `file yourfile.docx`. Renamed PDFs are a common culprit |

---

## 12. Exercises

Each exercise builds on the code above and is roughly ordered by difficulty.

1. **Compare the search modes.** In a small script, call `search_documents(deps, query, search_type=...)` with `"keyword"`, `"semantic"`, `"hybrid"` and `"fallback"`, and print the chunk ids and scores. Try one question about meaning ("how do we look after new employees?") and one with an exact name ("ConversePro launch"). Which chunks does hybrid find that a single search misses?
2. **Chunk size experiment.** Re-ingest with `CHUNK_MAX_TOKENS=128`, and then with `1024` (use `--clean`). Ask the same 5 questions each time. How do answer quality and citations change?
3. **Dimensions.** Use a new `PINECONE_INDEX_NAME` with `EMBEDDING_DIMENSION=3072`. Compare result scores and Pinecone storage usage.
4. **Embedding models.** Switch to `gemini-embedding-001` (new index name). Read how `GeminiEmbedder` switches to `task_type`. Do the results differ?
5. **Metadata filtering.** Add an optional `source: str | None` parameter to the tool and pass `filter={"source": {"$eq": source}}` to `index.query()`, so the user can say "only search the team handbook".
6. **Better citations.** Return the chunk's `headings` in `format_results_for_llm()` and update the prompt so answers cite the section as well as the document.
7. **Audio without PyTorch.** Gemini models accept audio input. Write `transcribe(path) -> str` using `client.aio.models.generate_content` with the audio file, then feed the transcript into the Markdown path of the pipeline.
8. **Tune the fusion.** Change `RRF_K` to 1, 60 and 1000 and print the merged candidate order from `hybrid_search()` before reranking. Then implement *weighted* RRF: multiply each list's contribution by a weight, e.g. 0.3 keyword / 0.7 semantic. Using your evaluation set from Exercise 9, does favouring one side help?
9. **Evaluation.** Write 20 question/expected-source pairs. Script a loop that calls `search_documents` and computes *hit rate @5* (does the expected source appear in the top 5?). Use it to judge exercises 2–4 with numbers instead of gut feeling.
10. **Web UI.** Pydantic AI agents have `agent.to_web()`, and FastAPI also works. Build a small web chat that reuses `create_agent` and `create_dependencies`.

---

## 13. Glossary

| Term | Meaning |
|---|---|
| **RAG** | Retrieval-Augmented Generation: fetch relevant text, then let the LLM answer using it |
| **Agentic RAG** | The LLM decides when and what to retrieve, using tools |
| **Embedding** | A vector of numbers representing the meaning of a text |
| **Dense vector** | An embedding where every position has a value. Captures meaning |
| **Sparse vector** | A vector that is almost all zeros. The non-zero positions are important words and their weights. Captures keywords |
| **Hybrid search** | Running dense (semantic) and sparse (keyword) search together and merging the results |
| **RRF** | Reciprocal Rank Fusion: merges ranked lists using `Σ 1/(k + rank)`, ignoring raw scores |
| **Fallback / routing** | Trying a cheap method first and switching to another only when it isn't good enough (`search_type="fallback"`) |
| **BM25** | The classic keyword-relevance formula. Sparse models are a learned version of the same idea |
| **Bi-encoder** | Embeds query and document separately. Fast, used for stage 1 |
| **Cross-encoder / reranker** | Scores a (query, document) pair together. Accurate, used for stage 2 |
| **Cosine similarity** | How aligned two vectors are (1 = same direction) |
| **Chunk** | A piece of a document small enough to embed and to fit in a prompt |
| **Token** | The unit LLMs read. About ¾ of an English word |
| **Namespace** | A partition within a Pinecone index |
| **Upsert** | Insert, or update if the id already exists |
| **Recall vs precision** | Recall: did we find all relevant chunks? Precision: are the chunks we returned actually relevant? |
| **Eventually consistent** | A write becomes visible to reads after a short delay, not instantly |
| **Grounding** | Making the LLM base its answer on provided sources rather than on memory |

---

### Credits

Based on [coleam00/MongoDB-RAG-Agent](https://github.com/coleam00/MongoDB-RAG-Agent), which used MongoDB Atlas vector + full-text search merged with RRF. Rebuilt on Gemini and Pinecone (hybrid search: dense + sparse indexes, RRF, reranking) with a CPU-only Docling pipeline for teaching.
