# MP2: Ask Your Documents

This project is a working retrieval-augmented generation (RAG) application built around the Week 7–9 RAG concepts:

```text
source documents
  -> parse
  -> redact PII
  -> chunk
  -> create OpenAI embeddings
  -> store vectors and metadata in Qdrant
  -> retrieve by cosine similarity and BM25
  -> fuse rankings
  -> generate a grounded, cited answer
  -> evaluate against golden questions
```

The command-line application is `mp2_rag.py`. It supports two separate profiles:

- **`documents`**: the original HR, security, and VPN documents in `Data/`
- **`mp2`**: the five Sherlock Holmes story summaries in `Data/mp2_corpus/`

The profiles use separate Qdrant aliases, so an ingested MP2 story index does not replace the original-document index.

## 1. Repository layout

```text
Ingestion-pipeline/
  mp2_rag.py                 CLI entry point: ingest, ask, validate
  requirements.txt           Python dependencies
  readme.md                  This detailed project guide
  Vocareum-Guide.md          Vocareum and Qdrant setup notes
  Project-Overview.md        Code-level implementation overview

  Config/
    settings.yml             Models, chunk sizes, retrieval settings, and aliases

  Data/
    MazzratyHR.pdf           Original HR document
    security_incident.docx   Original security document
    vpn_setup.html           Original VPN document
    mp2_corpus/              Five MP2 story text files

  src/ingestion/
    pipeline.py              Main parse -> redact -> chunk -> embed -> store flow
    embedding.py             OpenAI client and embedding calls
    pii.py                   PII detection and redaction
    guardrails.py            Question and answer guardrails
    retrieval.py             Dense retrieval, BM25, and reciprocal rank fusion
    answer.py                Prompt construction and citation validation
    Parsers/                 PDF, DOCX, HTML, Markdown, and TXT parsers
    Chunkers/                Recursive and story-section chunkers
    vectorstore/
      qdrant.py             Active Qdrant Cloud connection and snapshot logic

  prompts/
    system.txt               Grounded-answer system instructions
    answer.txt               Retrieved-context question template

  eval/
    goldenset.json           Original-document golden questions
    mp2_goldenset.json       MP2 predefined questions
    evaluate.py              Validation metrics and PII smoke test

  tests/
    test_project.py          Project behavior tests
    test_notebook.py         Notebook and fake-cloud tests
```

Legacy JSON and FAISS modules remain in the project for reference, but the active CLI does not use JSON or FAISS. The active vector store is Qdrant.

## 2. How the end-to-end pipeline works

### 2.1 Ingestion

The `ingest` command:

1. Reads supported files from the selected profile folder.
2. Extracts text from PDF, DOCX, HTML/HTM, Markdown, or TXT files.
3. Detects and redacts a small set of PII patterns across the complete document.
4. Splits text into chunks using story-aware chunking for MP2 or recursive chunking for the original documents.
5. Creates a deterministic chunk ID from the source filename, chunk number, and redacted text.
6. Calls OpenAI to embed each chunk in batches.
7. Creates a new physical collection in Qdrant.
8. Uploads vectors, redacted text, source metadata, and chunk metadata.
9. Atomically switches the profile alias to the new collection.

The redaction occurs before chunking, reducing the chance that an email or phone number is split across chunk boundaries. It is not a complete privacy solution.

### 2.2 Retrieval

The `ask` and `validate` commands:

1. Resolve the profile alias to the active physical Qdrant collection.
2. Load and pin the collection's redacted chunk payloads.
3. Redact and length-check the user's question.
4. Embed the question with the configured OpenAI embedding model.
5. Search the pinned Qdrant collection using cosine similarity.
6. Calculate BM25 lexical rankings in memory from the loaded chunks.
7. Combine dense and lexical rankings using reciprocal rank fusion (RRF).
8. Send the highest-ranked excerpts to the OpenAI chat model.
9. Return an answer and numbered citations only if the citation numbers are valid.

BM25 is rebuilt whenever a new process loads the data. There is no separate persistent BM25 index.

### 2.3 Answer safeguards

The answer module:

- Uses only the retrieved excerpts in the prompt.
- Asks the model not to invent information.
- Cleans the answer.
- Requires at least one valid citation number.
- Refuses when citations are missing or invalid.

The refusal text is:

```text
I cannot answer from the available documents.
```

Citation validation does not guarantee that a citation truly supports the statement. Answers and citations should still be reviewed manually.

## 3. Profile configuration

Profile selection is implemented in `select_profile()` in `mp2_rag.py`.

Aliases are configured in `Config/settings.yml`:

```yaml
qdrant_collection: mp2_chunks
mp2_qdrant_collection: mp2_sherlock
```

Keep these values different. They must also be unique and must not already exist as physical Qdrant collections.

| Profile | CLI value | Data folder | Golden set | Qdrant alias |
|---|---|---|---|---|
| Documents | `documents` or omitted | `Data/` | `eval/goldenset.json` | `qdrant_collection` |
| MP2 stories | `mp2` | `Data/mp2_corpus/` | `eval/mp2_goldenset.json` plus `data/learner_questions.jsonl` | `mp2_qdrant_collection` |

The `mp2` profile enables story-section chunking and attaches story title and section metadata to chunks. The documents profile uses the general recursive chunker.

## 4. Setup

### Linux or Vocareum

Run from the project directory:

```bash
cd /voc/work/Ingestion-pipeline

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The project is already prepared with a valid Linux virtual environment at `/voc/work/Ingestion-pipeline/.venv` in this workspace. Run commands using:

```bash
/voc/work/Ingestion-pipeline/.venv/bin/python
```

or activate it:

```bash
source /voc/work/Ingestion-pipeline/.venv/bin/activate
python --version
```

Do not copy a Windows virtual environment into Linux. A Linux `.venv` must contain a `bin/python` executable and Linux packages.

### Windows PowerShell

```powershell
cd "D:\RAG Project\Ingestion-pipeline\Ingestion-pipeline"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### Credentials

Create a private `.env` beside `mp2_rag.py`:

```text
OPENAI_API_KEY=your_openai_key
QDRANT_URL=https://your-qdrant-cluster-endpoint
QDRANT_API_KEY=your_qdrant_api_key
```

Vocareum may supply `OPENAI_API_KEY` through the process environment. Existing environment variables are used before the values in `.env`.

Qdrant URL requirements:

- The URL must use HTTPS.
- `QDRANT_API_KEY` must be valid.
- The API key needs permissions to read, create, and update collections and aliases.

Never commit `.env`, place real credentials in source code, print credentials in terminal output, or include them in screenshots or submitted files.

OpenAI usage may cost money, and ingestion/asking sends text or embeddings to external services. Run live operations only with authorization for the source data.

## 5. Running the project

Always confirm that the terminal is in the project directory:

```bash
cd /voc/work/Ingestion-pipeline
pwd
ls mp2_rag.py
```

Running `.venv/bin/python mp2_rag.py ...` from `/voc/work` produces a “No such file” error because `mp2_rag.py` is below `/voc/work/Ingestion-pipeline`.

### 5.1 Run the MP2 stories profile

Ingest the five story summaries:

```bash
.venv/bin/python mp2_rag.py ingest --profile mp2
```

Expected output includes:

```text
01_red_headed_league.txt: ... chunks, ... PII matches redacted
...
Staging Qdrant collection: mp2_sherlock_<unique-id>
Saved ... chunks to Qdrant alias mp2_sherlock.
```

Ask one question:

```bash
.venv/bin/python mp2_rag.py ask "Which story features Irene Adler?" --profile mp2
```

Ask several questions interactively:

```bash
.venv/bin/python mp2_rag.py ask --profile mp2
```

Type `quit` or `exit` to stop.

Validate against the MP2 golden set:

```bash
.venv/bin/python mp2_rag.py validate --profile mp2
```

### 5.2 Run the original documents profile

Ingest the PDF, DOCX, and HTML documents:

```bash
.venv/bin/python mp2_rag.py ingest
```

Ask a document question:

```bash
.venv/bin/python mp2_rag.py ask "How quickly should a security incident be reported?"
```

Start interactive mode:

```bash
.venv/bin/python mp2_rag.py ask
```

Validate:

```bash
.venv/bin/python mp2_rag.py validate
```

The original default profile uses:

- Data: `Data/`
- Golden set: `eval/goldenset.json`
- Alias: `mp2_chunks`

The HR PDF is marked draft and is not an approved policy.

### 5.3 Run from outside the project directory

Use absolute paths:

```bash
/voc/work/Ingestion-pipeline/.venv/bin/python \
  /voc/work/Ingestion-pipeline/mp2_rag.py validate --profile mp2
```

## 6. Updating text and the vector store

Qdrant does not monitor source files automatically.

If you edit or add an MP2 text file, first update the source file, then re-ingest:

```bash
.venv/bin/python mp2_rag.py ingest --profile mp2
```

If you edit or add an original document, re-ingest the default profile:

```bash
.venv/bin/python mp2_rag.py ingest
```

Re-ingestion does the following:

1. Parses the complete current source folder.
2. Creates a new physical Qdrant collection.
3. Uploads only the current documents and chunks.
4. Switches the profile alias to the new collection.

This means deleted or edited documents disappear from the active index, while old collections remain until manually deleted.

`ask` and `validate` do not update Qdrant. They load the currently active alias. Start a new process after re-ingestion if you want to ensure the new snapshot is loaded.

If you change `embedding_model` in `Config/settings.yml`, re-run ingest with the same profile. The existing collection's stored embedding-model metadata will be considered incompatible with the new model.

Do not run two ingestions concurrently for the same alias. An alias-switch timeout should be checked in the Qdrant dashboard because the switch may have completed successfully.

## 7. Retrieval settings

Current values are in `Config/settings.yml`:

| Setting | Purpose |
|---|---|
| `chunk_target` | Preferred chunk size in characters |
| `chunk_max` | Maximum chunk size used by recursive splitting |
| `top_k` | Number of final chunks supplied to the answer model |
| `candidate_k` | Candidate pool size for each retrieval method |
| `rrf_k` | Reciprocal rank fusion rank constant |
| `min_dense_score` | Minimum cosine score for dense Qdrant candidates |
| `embedding_model` | OpenAI embedding model |
| `chat_model` | OpenAI answer-generation model |
| `qdrant_collection` | Alias for original documents |
| `mp2_qdrant_collection` | Alias for MP2 stories |

These values affect recall and answer quality. A change to chunking or embedding settings should be followed by re-ingestion and validation.

## 8. Golden-set validation

### MP2 validation

[eval/mp2_goldenset.json](eval/mp2_goldenset.json) contains the two course
predefined questions. MP2 validation reads the other three from
`data/learner_questions.jsonl`; these are suggested drafts to rewrite yourself.
See the case-sensitive Vocareum folder setup and submission checklist in
[Vocareum-Guide.md](Vocareum-Guide.md).

Run:

```bash
.venv/bin/python mp2_rag.py validate --profile mp2
```

Add `--save` to replace the validation and Q&A placeholders with the actual
output and citations from the same run. This sends questions and context to
OpenAI and reads Qdrant; model calls may incur costs.

The output includes:

- The question
- The generated answer
- The numbered sources
- Source Hit@K
- Source Recall@K
- Source Precision@K
- MRR@K
- Expected-term checks
- Expected-source citation checks
- PII smoke-test precision and recall
- Average end-to-end time

### Original-document validation

```bash
.venv/bin/python mp2_rag.py validate
```

This reads [eval/goldenset.json](eval/goldenset.json), including one out-of-scope case.

Metrics are heuristic source-level signals, not final proof that an answer is factually correct or fully supported.

## 9. Offline tests

Run tests without making API calls:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The tests use fake OpenAI responses and local in-memory or temporary Qdrant clients. Passing tests verify project behavior, but they do not verify real API credentials or Cloud availability.

## 10. Saving validation output

Shell output can be saved for your submission:

```bash
.venv/bin/python mp2_rag.py validate --profile mp2 > mp2_validation.txt 2>&1
```

For a trace with deprecation warnings, keep `2>&1`. Review the file afterward for source citations and unexpected refusals.

The submitted reflection should describe specific technical observations, including:

- What worked
- What failed or surprised you
- What you would change
- Which Q&A was hardest or most interesting

Specific examples are more useful than generic statements such as “RAG is difficult.”

## 11. Troubleshooting

| Problem | Action |
|---|---|
| `No such file or directory` for `mp2_rag.py` | Run `cd /voc/work/Ingestion-pipeline` first or use the absolute script path. |
| `No module named ...` | Activate `.venv` and run `python -m pip install -r requirements.txt`. |
| Missing `pip` in `.venv` | Recreate with virtualenv or another Linux-compatible environment. Do not reuse a Windows `.venv`. |
| `Set OPENAI_API_KEY ...` | Set the environment variable or private project `.env`. Do not print or share the key. |
| `Set QDRANT_URL ...` | Set an HTTPS Qdrant Cloud cluster URL in `.env` or the environment. |
| `Set QDRANT_API_KEY ...` | Set a valid private Qdrant API key with collection permissions. |
| `No Qdrant index found` | Run ingest using the same profile and verify the alias in `settings.yml`. |
| Existing collection uses alias name | Choose a new alias in `settings.yml`; the code will not replace a collection by alias name. |
| PDF yields no text | Use a text-based PDF or OCR before ingestion. Scanned PDFs are not extracted. |
| Answer is refused | Check that documents contain the answer, verify the active alias, and re-ingest after source changes. |
| Answer or citations look incorrect | Manually inspect the source chunk and wording. Metrics do not prove factual correctness. |
| Staging collection remains | This is intentional retention. Inspect the Qdrant dashboard and delete only confirmed unused collections. |

## 12. Privacy and operational limitations

- Regex PII detection misses many formats and may miss names, addresses, and other sensitive entities.
- Source filenames, redacted text, metadata, and embedding vectors may still reveal sensitive information.
- OpenAI and Qdrant receive document text or embeddings during live operations.
- Old Qdrant snapshots remain until manually removed and may consume free-tier capacity.
- BM25 is a small in-memory lexical index rather than a separate production search server.
- There is no OCR, distributed locking, role-based access control, comprehensive audit logging, reranking, or semantic faithfulness grader.
- `ask` and `validate` do not prove an answer is correct; every citation should be checked against the source.

For production use, add stronger PII detection, access control, auditing, retention controls, OCR, data backup, monitoring, and human review before processing sensitive documents.