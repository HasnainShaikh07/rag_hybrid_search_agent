# Gemini + PostgreSQL (Supabase) RAG Agent

A small, readable **Agentic RAG** (Retrieval-Augmented Generation) system you can run on a normal laptop, with no GPU and no PyTorch.

> **Two branches, two databases.** This is the **`supabase`** branch: everything lives in PostgreSQL with the pgvector extension (Supabase, Neon, or a local Docker container), and the search follows the original project's approach (keyword + semantic, merged with RRF, **no reranker**). The **`main`** branch does the same job on **Pinecone** and adds a hosted reranker. Comparing the two branches is itself a good lesson: `git diff main supabase -- src/`.

- **Google Gemini** is the LLM (`gemini-3.8-flash`) and creates the embeddings (`gemini-embedding-2`).
- **PostgreSQL + pgvector** is the database. One `chunks` table holds the text, the embedding (for semantic search) and a `tsvector` column (for keyword search).
- **Hybrid search**: Postgres full-text (keyword) search and pgvector (semantic) search run side by side, and their results are merged with **Reciprocal Rank Fusion**.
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
| Storing and searching vectors in **plain PostgreSQL** with pgvector | `src/vector_store.py` |
| Keyword search with Postgres **full-text search** (`tsvector`, `ts_rank`) | `src/vector_store.py` |
| **Hybrid search** and merging result lists with **Reciprocal Rank Fusion** | `src/tools.py` |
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
        C --> D[Gemini<br/>embeddings]
        D --> E[(PostgreSQL<br/>chunks table:<br/>content + embedding + fts)]
    end

    subgraph Query["② Query (every question)"]
        Q[User question] --> AG[Pydantic AI agent<br/>+ Gemini LLM]
        AG -- "decides to call<br/>search_knowledge_base" --> K1[Full-text search<br/>tsvector · top 20]
        AG --> EQ[Gemini<br/>embed query]
        EQ --> S1[pgvector search<br/>cosine · top 20]
        K1 --> RRF[Reciprocal Rank<br/>Fusion merge<br/>keep best 5]
        S1 --> RRF
        RRF -- passages + sources --> AG
        AG --> R[Answer with citations]
    end

    E -.-> K1
    E -.-> S1
```

**In words:**

1. **Ingestion:**
   - Docling reads each file and turns it into a structured document.
   - The chunker splits that document into pieces of about 512 tokens each.
   - Gemini turns each chunk into a *dense* vector (768 numbers that capture its meaning).
   - Each chunk is written as **one row** in Postgres: its text, its vector, and its source. Postgres itself derives the keyword column (`fts`) from the text, so no extra model is needed for keyword search.
2. **Query:**
   - The user asks a question, and the Gemini LLM decides whether it needs to search.
   - If it does, it calls our tool. The tool runs two searches at the same time: **keyword** (Postgres full-text search: the 20 chunks sharing the most query words) and **semantic** (pgvector: the 20 chunks closest in meaning).
   - **Reciprocal Rank Fusion** merges the two lists. Chunks that both searches found rise to the top, and the best 5 are kept.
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

**Dimensions.** `gemini-embedding-2` gives 3072 numbers by default. We ask for **768** (`output_dimensionality`), which takes 4× less storage and is faster, for a small loss in quality. The `vector(768)` column in Postgres *must* match this number.

### 3.3 Vector search inside PostgreSQL (pgvector)

A **vector database** stores many vectors and quickly finds the *k* nearest ones to a query vector. You don't need a special product for this: the **pgvector** extension adds it to ordinary PostgreSQL, which you may already know. Supabase enables it with one click (it's also created automatically by our ingestion script).

What pgvector adds, and where we use it:

| pgvector feature | In our schema (`src/vector_store.py → schema_sql`) |
|---|---|
| A `vector(N)` column type | `chunks.embedding vector(768)` |
| Distance operators: `<=>` cosine, `<->` L2, `<#>` inner product | `ORDER BY embedding <=> $1` (smallest cosine distance first) |
| Approximate nearest-neighbour indexes (HNSW, IVFFlat) | `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops)` |

Because it's just Postgres, the chunks sit next to normal columns and tables. You can `JOIN`, filter with `WHERE`, use transactions, and inspect everything with SQL:

```sql
SELECT d.title, c.chunk_index, left(c.content, 60)
FROM chunks c JOIN documents d ON d.id = c.document_id
ORDER BY d.title, c.chunk_index;
```

The schema is two tables:

```
documents (id, title, source, created_at)
chunks    (id, document_id → documents ON DELETE CASCADE, chunk_index, content,
           headings, token_count, embedding vector(768), fts tsvector)
```

### 3.4 Chunking

We don't embed whole documents. A 20-page PDF squeezed into one vector would be a blurry average of everything in it. Instead, we split documents into **chunks**.

- **Too big:** the vector is vague, and you waste LLM context on irrelevant text.
- **Too small:** each chunk loses its context ("It increased 40%." Increased *what*?).

Docling's **HybridChunker** gets the balance right in two ways:

1. It splits along the document's *structure* (sections, paragraphs, tables, lists) rather than every N characters.
2. It makes sure no chunk is over `max_tokens`, and merges small neighbouring pieces that share a heading.
3. `contextualize()` **adds the heading path to the start of each chunk**. That way a chunk saying "15-day minimum" is embedded together with "Benefits > Time Off". This single trick improves retrieval a lot.

### 3.5 Keyword vs semantic search

There are two ways to find a chunk, and each has a blind spot:

| | Keyword search (Postgres full-text) | Semantic search (pgvector) |
|---|---|---|
| Uses | The `fts tsvector` column + GIN index | The `embedding vector(768)` column + HNSW index |
| Scored by | `ts_rank` (how often, and how many, query words appear) | Cosine similarity of Gemini embeddings |
| Finds | "ConversePro" ↔ "ConversePro", "INV-2041" ↔ "INV-2041" | "vacation policy" ↔ "time off, PTO" |
| Misses | Synonyms and paraphrases | Sometimes blurs exact codes and rare names |
| Cost per query | Free: it runs inside the database | One Gemini embedding call |

**How Postgres full-text search works.** `to_tsvector('english', content)` turns text into a sorted list of *lexemes*: it lower-cases words, drops stop-words ("the", "is", "what") and **stems** them, so "launches", "launched" and "launching" all become `launch`. Our `fts` column is `GENERATED ALWAYS AS (to_tsvector('english', content)) STORED`, so Postgres keeps it up to date by itself.

The question goes through the same process with `plainto_tsquery`. That joins the words with AND (`'conversepro' & 'launch'`), which is too strict for natural questions, since almost no chunk contains every word. We switch AND to OR, so a chunk matches if it has *any* of the keywords and `ts_rank` puts the chunks with more (and rarer) keywords first:

```sql
replace(plainto_tsquery('english', $1)::text, ' & ', ' | ')::tsquery
```

Try it in the Supabase SQL editor:

```sql
SELECT to_tsvector('english', 'ConversePro launches in Q3');
--  'conversepro':1 'launch':2 'q3':4
SELECT plainto_tsquery('english', 'When is ConversePro launching?');
--  'conversepro' & 'launch'
```

> On the `main` branch, keyword search uses a *learned sparse* model hosted by Pinecone instead. It does the same job (weights for the important words) but is learned from data. Postgres' version is classic, rule-based and free.

### 3.6 Hybrid search: run both, merge with Reciprocal Rank Fusion

Since each search has a blind spot, **hybrid search runs both on every question and merges the results**, so each covers the other's weakness. The two searches run at the same time (`asyncio.gather`), so hybrid takes about as long as the slower of the two, not the sum.

Now we have two top-20 lists. How do we merge them? Their scores **can't be compared**: `ts_rank` values are small numbers like 0.06, while cosine similarity is about 0–1. **Reciprocal Rank Fusion (RRF)** solves this by ignoring the scores and using only each chunk's **rank** (position):

```
RRF(chunk) = Σ  1 / (k + rank)        summed over every list the chunk appears in; k = 60
```

A worked example:

| Chunk | Keyword rank | Semantic rank | RRF score |
|---|---|---|---|
| A | 1 | not found | 1/61 = 0.0164 |
| C | 3 | 2 | 1/63 + 1/62 = **0.0320** |
| D | not found | 1 | 1/61 = 0.0164 |

Chunk C wasn't first in either list, but **both searches agreed** it was relevant, so it wins. The top `DEFAULT_MATCH_COUNT` (5) chunks of the merged list are what the LLM receives. This is the same algorithm the original MongoDB version of this project used (`reciprocal_rank_fusion` in `src/tools.py`). The constant `k=60` comes from the paper that introduced RRF (Cormack et al., 2009). A larger `k` shrinks the gap between rank 1 and rank 10.

Real examples from the sample documents:
- **"What was decided about the ConversePro launch?"** Keyword search nails the exact product name. Semantic search also finds launch and roadmap discussions. Chunks found by both rise to the top.
- **"How do we look after new employees?"** The answer is in the handbook's "Mentor Program" and "Your first week" sections, which share few words with the question. Semantic search finds them; keyword search contributes little, and that's fine.

#### Other search modes (for comparison)

The agent's tool takes a `search_type` argument. `"hybrid"` is the default; the others exist so you can compare designs (Exercise 1):

| `search_type` | What it does |
|---|---|
| `"hybrid"` *(default)* | Keyword + semantic at the same time, merged with RRF |
| `"keyword"` | Postgres full-text search only (no Gemini call) |
| `"semantic"` | pgvector search only |

The CLI prints which search produced the results on every turn (`✓ Found 5 relevant chunks via hybrid search`).

### 3.7 Why there is no reranker on this branch

A **reranker** (cross-encoder) is a second model that reads the question *together with* each candidate chunk and re-scores it. It's more accurate than vector similarity, but it's another model to call on every question.

The original project (MongoDB) did **not** use one: RRF's order was the final order. This branch follows that approach, so the pipeline is simpler, cheaper and has no extra service. The `main` branch adds Pinecone's hosted `bge-reranker-v2-m3` after RRF. If you want to see what a reranker adds, compare the same questions on both branches (Exercise 8).

| | This branch (`supabase`) | `main` branch (Pinecone) |
|---|---|---|
| Keyword search | Postgres full-text (`tsvector`) | Pinecone sparse model |
| Semantic search | pgvector | Pinecone dense index |
| Merge | RRF | RRF |
| Final ordering | RRF order | Reranker (`bge-reranker-v2-m3`) |
| Services needed | Gemini + Postgres | Gemini + Pinecone |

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
| **PostgreSQL with pgvector** | A free [Supabase](https://supabase.com) project (recommended), or local Docker (below) |

No GPU or CUDA is required.

### 4.2 Install

```bash
git clone <this-repo-url>
cd <repo-folder>
uv sync            # creates .venv and installs pinned versions from uv.lock
```

The install is roughly 370 MB and contains **no PyTorch**. You can check with `uv pip list | grep -i torch`, which should print nothing.

### 4.3 Set up the database

**Option A: Supabase (recommended)**

1. Create a project at <https://supabase.com/dashboard> and choose a database password.
2. Click **Connect** (top of the project page), choose **Session pooler**, and copy the URI. It looks like:
   ```
   postgresql://postgres.abcdefghijkl:[YOUR-PASSWORD]@aws-0-eu-central-1.pooler.supabase.com:5432/postgres
   ```
   Replace `[YOUR-PASSWORD]` with your database password (no brackets).

   *Why the session pooler?* The "Direct connection" host only works over IPv6, which many home networks don't have. The session pooler works everywhere. (The *transaction* pooler on port 6543 also works, because we turn off asyncpg's prepared-statement cache.)
3. You don't need to create any tables. The ingestion script enables pgvector and creates the tables and indexes for you (you can still look at them afterwards in the **Table Editor**).

**Option B: local Docker**

```bash
docker run -d --name rag-pg -e POSTGRES_PASSWORD=postgres -p 5432:5432 pgvector/pgvector:pg17
# DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres
```

### 4.4 Configure

```bash
cp .env.example .env
# then edit .env and set GEMINI_API_KEY and DATABASE_URL
```

Check that everything works:

```bash
uv run python -m src.check_config
```

```
1. Settings
  ✓ GEMINI_API_KEY   AIza...x9Q2
  ✓ DATABASE_URL     host aws-0-eu-central-1.pooler.supabase.com
2. Gemini
  ✓ LLM gemini-3.8-flash replied: 'OK'
  ✓ Embeddings gemini-embedding-2: 768 dimensions
3. PostgreSQL
  ✓ Connected (PostgreSQL 17.4)
  ✓ pgvector 0.8.0 available (ingestion will enable it)
  ✓ Tables not created yet (ingestion will create them)

ALL CHECKS PASSED
```

### 4.5 Ingest the sample documents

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

The first run **enables pgvector and creates the tables and indexes** for you. Open the Supabase **Table Editor** afterwards to see your chunks as ordinary rows.

Other options:
- Re-run the command any time. Each file's old chunks are replaced, never duplicated.
- `--clean` deletes all stored documents first.
- `-d path/to/folder` ingests your own documents.

### 4.6 Chat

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
│   ├── vector_store.py     # PostgresStore: schema, writes, pgvector + full-text search
│   ├── dependencies.py     # AgentDependencies + create_dependencies() (open once, close always)
│   ├── tools.py            # search_documents(): keyword + semantic → RRF
│   ├── prompts.py          # the system prompt
│   ├── agent.py            # Pydantic AI agent with the search_knowledge_base tool
│   ├── cli.py              # streaming terminal chat
│   ├── check_config.py     # sanity check for .env, Gemini and the database
│   └── ingestion/
│       ├── chunker.py      # Docling converter (CPU-only) + HybridChunker
│       └── ingest.py       # pipeline: find files → convert → chunk → embed → store
├── tests/                  # offline tests (fakes) + optional real-Postgres tests
├── documents/              # sample knowledge base
├── .env.example            # copy to .env
└── pyproject.toml          # dependencies
```

**Layering rule:** each file depends only on files *above* it in this list. For example, `vector_store.py` knows nothing about agents, and `agent.py` knows nothing about Postgres. That's why the `main` and `supabase` branches differ mostly in **one file**, `vector_store.py`.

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

### Step 4: embed with Gemini (`embeddings.py`)

```python
vectors = await embedder.embed_documents([c.text for c in chunks], [title] * len(chunks))
```

`embed_documents()` sends chunks to Gemini in batches of `EMBEDDING_BATCH_SIZE`. Two details are worth noticing:

```python
contents = [types.Content(parts=[types.Part(text=t)]) for t in texts]
```

1. **Each text is wrapped in its own `Content`.** If you pass `gemini-embedding-2` a plain list of strings, it returns *one combined* embedding for all of them. That bug is easy to miss: nothing errors, the vectors are just wrong. `_embed()` also checks that it got back exactly as many vectors as it sent.
2. **HTTP 429 (rate limit) is retried with exponential backoff** (2s, 4s, 8s…). Free tiers have rate limits, and a robust pipeline expects them.

There is no keyword-model step: Postgres computes the `fts` column itself when the row is inserted.

### Step 5: store in Postgres (`vector_store.py`)

```python
async with conn.transaction():
    DELETE FROM documents WHERE id = $1          -- old chunks go too (ON DELETE CASCADE)
    INSERT INTO documents (id, title, source) ...
    INSERT INTO chunks (id, document_id, chunk_index, content, headings, token_count, embedding) ...
```

- **One transaction:** if anything fails halfway, the old version of the document is still there. Readers never see a half-written document.
- **Delete before insert:** if a file got shorter (10 chunks → 7), chunks 8–10 would otherwise stay behind. `ON DELETE CASCADE` removes every old chunk when the document row is deleted.
- **Stable IDs:** the same file always gets the same ids (`team-handbook-md#0003`), so re-ingesting never creates duplicates.
- **`register_vector`** (from the `pgvector` Python package) teaches asyncpg to send Python lists as `vector` values. It runs on every new pool connection (`init=`).

---

## 7. Code walkthrough: answering a question

### Step 1: the CLI starts (`cli.py`)

```python
settings = get_settings()
agent = create_agent(settings)
async with create_dependencies(settings) as deps:   # opens the DB pool ONCE
    ...chat loop...                                  # closes it on exit, even after errors
```

### Step 2: the agent decides (`agent.py`)

```python
agent = Agent(get_llm_model(settings), deps_type=AgentDependencies, instructions=MAIN_SYSTEM_PROMPT)
agent.tool(search_knowledge_base)
```

The LLM sees the tool's name, docstring and parameters (`query: str, match_count: int = 5, search_type: "hybrid" | "keyword" | "semantic" = "hybrid"`). Because `search_type` is a `Literal`, the LLM is told exactly which values are allowed. If it decides to search, Pydantic AI calls our function and passes `ctx.deps`, the object holding the embedder and the store. **Credentials never go through the LLM.**

### Step 3: retrieve (`tools.py`)

```python
# both searches run concurrently, then RRF merges them
keyword, semantic = await asyncio.gather(
    keyword_search(deps, query, top_k=20),    # Postgres full-text search
    semantic_search(deps, query, top_k=20),   # Gemini embed → pgvector
)
merged = reciprocal_rank_fusion([keyword, semantic], k=60)
final = merged[:match_count]                  # no reranker: RRF order is final
```

The two SQL queries behind them (`vector_store.py`):

```sql
-- semantic
SELECT ..., 1 - (embedding <=> $1) AS score FROM chunks ORDER BY embedding <=> $1 LIMIT 20;
-- keyword
SELECT ..., ts_rank(fts, query) AS score FROM chunks WHERE fts @@ query ORDER BY score DESC LIMIT 20;
```

`asyncio.gather` matters here: both searches wait on the network, so running them together takes about as long as the slower one instead of the sum of both. The pool has several connections, so the two queries really do run in parallel.

Each result records `found_by` (`"hybrid"`, `"keyword"` or `"semantic"`). `format_results_for_llm()` puts that in its first line, which is what the CLI prints after each search.

### Step 4: format for the LLM

`format_results_for_llm()` numbers each passage and labels it with its source, so the model can cite it:

```
[1] Source: NeuralFlow AI - Mission and Goals (mission-and-goals.md)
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
| `DATABASE_URL` | *required* | Postgres connection string (Supabase session pooler, or local) |
| `LLM_MODEL` | `gemini-3.8-flash` | Chat model. Try `gemini-3.5-flash-lite` for cheaper and faster |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | Or `gemini-embedding-001` (uses `task_type`) |
| `EMBEDDING_DIMENSION` | `768` | **Must match the `vector(N)` column.** Changing it means `DROP TABLE chunks, documents;` and re-ingesting. pgvector's HNSW index supports up to 2000 dimensions |
| `EMBEDDING_BATCH_SIZE` | `50` | Chunks per embedding request |
| `RETRIEVAL_CANDIDATES` | `20` | How many chunks *each* search fetches before the RRF merge |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `DEFAULT_MATCH_COUNT` | `5` | Results returned when the agent doesn't specify |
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

### 9.3 Postgres instead of a dedicated vector database

| You gain | You pay |
|---|---|
| One system for text, vectors, keywords and metadata, queried with SQL | You manage indexes and connection pooling yourself |
| Transactions: a re-ingested document is replaced atomically | Very large collections (tens of millions of vectors) need more tuning than a managed vector DB |
| Keyword search is built in and free (`tsvector`) | Postgres full-text search is rule-based; it doesn't learn which words matter like a sparse model |
| Free tiers everywhere (Supabase, Neon) and runs locally in Docker | |

### 9.4 RRF without a reranker
Following the original project, RRF's order is final. It's simpler and needs no extra service or per-question cost. The trade-off: RRF only knows *ranks*, not whether a chunk actually answers the question, so occasionally a chunk that ranks moderately in both searches beats a better one that only one search found. A reranker (the `main` branch) fixes that at the price of another model call.

### 9.5 768 dimensions
A good balance of quality, storage and speed. 3072 is somewhat more accurate but uses 4× the storage. Try it yourself in Exercise 3.

### 9.6 Dependencies are created once
`create_dependencies()` opens the database connection pool once per session and **always** closes it (it's an `async with` context manager). A common beginner mistake is to open a new database connection inside the tool on every call. That's slow, and it leaks connections whenever an exception skips the cleanup.

### 9.7 Everything async
Network calls (Gemini, Postgres via asyncpg) use `await`, so the program never blocks while waiting. CPU-bound Docling work runs in a thread via `asyncio.to_thread`.

---

## 10. Testing

```bash
uv run pytest -v
```

**The unit tests run offline.** They need no API keys or database, cost nothing, and run in seconds. That's possible because of two techniques:

1. **Fakes:** `tests/conftest.py` defines `FakeEmbedder` and `FakeStore`, which have the same methods as the real classes but return canned data. Because the code depends on *behaviour* (`embed_query`, `query_dense`, `query_keyword`) rather than on Postgres itself, the fakes slot right in.
2. **`TestModel`:** Pydantic AI's built-in fake LLM. It calls every tool and then returns a summary, so `tests/test_agent.py` can check the agent wiring without calling Gemini.

**Real-database tests** (`tests/test_postgres_store.py`) run the actual SQL against Postgres with tiny 4-dimensional hand-made vectors (no Gemini needed). They are skipped unless you set `TEST_DATABASE_URL`. **They drop the `chunks` and `documents` tables**, so use a throwaway database:

```bash
docker run -d --name rag-pg-test -e POSTGRES_PASSWORD=test -p 55432:5432 pgvector/pgvector:pg17
TEST_DATABASE_URL=postgresql://postgres:test@localhost:55432/postgres uv run pytest -v
```

| Test file | What it checks |
|---|---|
| `test_chunker.py` | Real Docling conversion of the sample docs, token limits, headings kept, **no torch installed** |
| `test_embeddings.py` | Query/document prefixes, one `Content` per text, batching, 429 retry |
| `test_tools.py` | RRF maths, hybrid runs both searches and favours overlap, single searches, `match_count` cap |
| `test_ingest.py` | Stable IDs, title extraction, chunk records |
| `test_agent.py` | The agent calls the tool, and the CLI streaming loop keeps history |
| `test_postgres_store.py` | Schema creation, cosine ordering, stemmed OR keyword search, atomic replace, hybrid end-to-end, dimension check |

Lint and format with:

```bash
uv run ruff check src tests && uv run ruff format src tests
```

---

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `Could not load settings: ... gemini_api_key Field required` | No `.env` file, or the key name is wrong. `cp .env.example .env` and fill it in |
| `Table 'chunks' not found` when chatting | Run ingestion first. It creates the tables |
| `could not translate host name` / connection timeout to `db.<ref>.supabase.co` | That's the IPv6-only direct host. Use the **Session pooler** URI (§4.3) |
| `password authentication failed` | Wrong password, or `[YOUR-PASSWORD]` brackets left in the URL. Special characters in the password must be URL-encoded (`@` → `%40`) |
| `prepared statement "..." already exists` | Only happens if you removed `statement_cache_size=0`; poolers don't support prepared statements |
| Keyword search returns nothing for a query | The query had only stop-words, or none of its words appear in the documents. Hybrid mode still returns the semantic results |
| `Column chunks.embedding has dimension 3072, but EMBEDDING_DIMENSION is 768` | You changed the dimension. `DROP TABLE chunks, documents;` and re-ingest |
| `429 RESOURCE_EXHAUSTED` from Gemini | Free-tier rate limit. The embedder retries automatically. If it still fails, lower `EMBEDDING_BATCH_SIZE` or wait a minute |
| A PDF ingests with `0 chunks` / "no text extracted" | It's a scanned PDF (images only). See §9.1 |
| `404 ... model not found` | The model name was retired. Update `LLM_MODEL` / `EMBEDDING_MODEL` in `.env` |
| A `.docx` file fails to convert | Check it really is a Word file: `file yourfile.docx`. Renamed PDFs are a common culprit |

---

## 12. Exercises

Each exercise builds on the code above and is roughly ordered by difficulty.

1. **Compare the search modes.** In a small script, call `search_documents(deps, query, search_type=...)` with `"keyword"`, `"semantic"` and `"hybrid"`, and print the chunk ids and scores. Try one question about meaning ("how do we look after new employees?") and one with an exact name ("ConversePro launch"). Which chunks does hybrid find that a single search misses?
2. **Chunk size experiment.** Re-ingest with `CHUNK_MAX_TOKENS=128`, and then with `1024` (use `--clean`). Ask the same 5 questions each time. How do answer quality and citations change?
3. **Dimensions.** Drop the tables and re-ingest with `EMBEDDING_DIMENSION=1536`. Compare result scores and table size (`SELECT pg_size_pretty(pg_total_relation_size('chunks'));`). Why does 3072 fail to build the HNSW index, and how would `halfvec` fix it?
4. **Embedding models.** Switch to `gemini-embedding-001` (drop the tables first). Read how `GeminiEmbedder` switches to `task_type`. Do the results differ?
5. **Filtering with SQL.** Add an optional `source: str | None` parameter to the tool and add `WHERE d.source = $3` to both queries, so the user can say "only search the team handbook".
6. **Better citations.** Return the chunk's `headings` in `format_results_for_llm()` and update the prompt so answers cite the section as well as the document.
7. **Audio without PyTorch.** Gemini models accept audio input. Write `transcribe(path) -> str` using `client.aio.models.generate_content` with the audio file, then feed the transcript into the Markdown path of the pipeline.
8. **Tune the fusion, then compare with a reranker.** Change `RRF_K` to 1, 60 and 1000 and print the merged order from `hybrid_search()`. Then implement *weighted* RRF (e.g. 0.3 keyword / 0.7 semantic). Finally, check out the `main` branch and ask the same questions: what does its reranker change?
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
| **Sparse vector** | A vector that is almost all zeros; the non-zero positions are important words. The `main` branch uses these for keyword search |
| **Hybrid search** | Running semantic (vector) and keyword (full-text) search together and merging the results |
| **RRF** | Reciprocal Rank Fusion: merges ranked lists using `Σ 1/(k + rank)`, ignoring raw scores |
| **pgvector** | PostgreSQL extension adding a `vector` type, distance operators and ANN indexes |
| **tsvector / tsquery** | Postgres full-text search types: a document's stemmed keywords, and a search expression |
| **Stemming** | Reducing words to a root form ("launching" → "launch") so different forms match |
| **HNSW** | Hierarchical Navigable Small World: the graph index pgvector uses for fast approximate nearest-neighbour search |
| **BM25** | The classic keyword-relevance formula. Learned sparse models (the `main` branch) are a learned version of the same idea |
| **Bi-encoder** | Embeds query and document separately (what Gemini embeddings are) |
| **Cross-encoder / reranker** | Scores a (query, document) pair together. Used on the `main` branch only |
| **Cosine similarity** | How aligned two vectors are (1 = same direction) |
| **Chunk** | A piece of a document small enough to embed and to fit in a prompt |
| **Token** | The unit LLMs read. About ¾ of an English word |
| **Transaction** | A group of SQL statements that either all succeed or all fail |
| **Recall vs precision** | Recall: did we find all relevant chunks? Precision: are the chunks we returned actually relevant? |
| **Grounding** | Making the LLM base its answer on provided sources rather than on memory |

---

### Credits

Based on [coleam00/MongoDB-RAG-Agent](https://github.com/coleam00/MongoDB-RAG-Agent), which used MongoDB Atlas vector + full-text search merged with RRF. This branch rebuilds it on Gemini and PostgreSQL/pgvector (Supabase), keeping the original's keyword + semantic search with RRF and no reranker, with a CPU-only Docling pipeline for teaching. The `main` branch uses Pinecone with a reranker.
