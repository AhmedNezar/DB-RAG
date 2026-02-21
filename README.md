# SQL RAG Chatbot Documentation

## Overview

This project is a Retrieval-Augmented Generation (RAG) powered SQL chatbot built using:

- Streamlit (UI)
- LangChain
- Google Gemini (LLM + Embeddings)
- PostgreSQL (Railway hosted)
- SQLAlchemy

The system allows users to ask natural language questions about a PostgreSQL database. It retrieves relevant few-shot examples using semantic search, generates SQL queries using an LLM, executes them, and returns a natural language answer.

---

# Architecture

User Question
      ↓
Retrieve Similar Examples (Vector Store)
      ↓
Inject Schema + Examples into Prompt
      ↓
LLM Generates SQL
      ↓
Execute SQL on PostgreSQL
      ↓
LLM Generates Final Answer

---

# app.py

## Responsibilities

- Streamlit UI
- Database connection
- Schema extraction
- SQL generation chain
- SQL execution
- Final answer generation

---

## 1. Database Connection

```python
DB_URL = "postgresql://<user>:<password>@<host>:<port>/<db>"
engine = create_engine(DB_URL)
```

Connects to Railway PostgreSQL database.

---

## 2. Schema Extraction

```python
@st.cache_data
def get_schema():
```

- Queries `information_schema.columns`
- Formats all tables and columns
- Injected into SQL generation prompt

This helps the LLM understand database structure.

---

## 3. SQL Generation Prompt

The prompt includes:

- Database schema
- Retrieved few-shot examples
- User question
- Strict SQL formatting rules

Key rules enforced:

- Double quotes around all table/column names
- No markdown output
- Date casting when necessary

Chain:

```python
write_sql_chain = (
    sql_prompt
    | llm
    | StrOutputParser()
    | clean_sql_output
)
```

---

## 4. SQL Execution

```python
def run_query(query):
```

- Executes generated SQL using SQLAlchemy
- Returns Pandas DataFrame
- Handles execution errors

---

## 5. Final Answer Generation

After retrieving results, a second LLM chain:

```python
answer_chain
```

- Takes user question
- Takes SQL results
- Produces natural language explanation

---

# rag.py

## Responsibilities

- Load few-shot examples
- Create embeddings
- Store in vector store
- Retrieve relevant examples

---

## 1. Embeddings

```python
embedding = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)
```

Only natural language questions are embedded.

SQL queries are stored in metadata.

---

## 2. Loading fewshots.json

JSON structure:

```json
{
  "naturalQuestion": "How many customers are in the USA?",
  "sqlQuery": "SELECT COUNT(*) ..."
}
```

Processing logic:

- `page_content` = naturalQuestion
- `metadata["sql"]` = sqlQuery

This ensures:

- Similarity search compares questions only
- SQL is retrieved after similarity match

---

## 3. Retrieval Function

```python
def retrieve_context(query: str):
```

Steps:

1. Perform similarity search (k=3)
2. Format retrieved examples as:

```
Question: ...
Query: ...
```

3. Return serialized string

These examples are injected into the SQL prompt.

---

# Design Decisions

## Why embed only naturalQuestion?

Embedding SQL introduces structural tokens that distort semantic similarity.

Since user queries are natural language, embeddings should compare natural language only.

SQL is stored in metadata and injected after retrieval.

---

# How to Run

1. Install dependencies
2. Set environment variables (.env)
3. Run:

```bash
streamlit run app.py
```

---

# Summary

This system implements a structured RAG pipeline for SQL generation:

- Schema-aware prompting
- Few-shot retrieval
- Semantic search
- LLM-based SQL generation
- SQL execution
- Natural language explanation

It is production-extendable and interview-ready.

