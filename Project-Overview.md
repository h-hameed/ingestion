# Project overview: how the code works



## 1. Folder and file map

```text
Ingestion-pipeline/
  readme.md                         Summary and Windows setup
  Vocareum-Guide.md                 Vocareum and Qdrant setup
  Project-Overview.md               This explanation
  requirements.txt                  Python packages
  .env.example                      Example names, no real credentials
  .gitignore                        Excludes .env, .venv, caches, old storage
  mp2_rag.py                        Main command-line entry point
  Config/
    settings.yml                    Models, chunk and retrieval settings, alias
    Pipinstallation.py              Original optional OpenAI setup example
  Data/
    mp2_corpus/                     Five learner story summaries
    MazzratyHR.pdf                  HR working-hours and leave draft
    security_incident.docx          Security incident policy
    vpn_setup.html                  VPN instructions
  src/ingestion/
    pipeline.py                     Main ingestion steps
    embedding.py                    OpenAI client and embedding request
    pii.py                          Regex PII detection and redaction
    guardrails.py                   Simple input/output checks and refusal text
    retrieval.py                    BM25, Qdrant search and rank fusion
    answer.py                       Prompting, answer and citation handling
    store.py                        Legacy JSON compatibility import; not used
    logging.py, logs                Original unused logging placeholders
    Parsers/
      parse_document.py             Selects parser using the file extension
      Parse_pdf.py                  Extracts PDF page text
      Parse_docx.py                 Extracts Word paragraphs and tables
      Parse_html.py                 Removes navigation/scripts, extracts text
    Chunkers/
      recursive_chunker.py          Active recursive chunking function
      story_chunker.py              MP2 story title and section handling
      fixed_chunker.py              Placeholder, not used
      custom_chunker.py             Placeholder, not used
    vectorstore/
      qdrant.py                     Active Qdrant connection, write and load
      json_store.py                 Earlier local JSON implementation; not used
      faiss.py                      Placeholder, not used
  prompts/
    system.txt                      Grounding and citation instructions
    answer.txt                      Question and context template
  eval/
    goldenset.json                  Six example questions and expectations
    mp2_goldenset.json              Two course predefined questions
    evaluate.py                     KPI and small PII smoke-test calculations
  tests/
    test_project.py                 Offline tests, fake OpenAI, local Qdrant
```

## 2. Program entry point

`mp2_rag.py` uses `argparse` to choose `ingest`, `ask`, or `validate`.
`load_dotenv(ROOT / ".env")` loads private settings without overriding
existing environment variables. `Config/settings.yml` is then read and
`make_client()` creates the OpenAI client. `make_qdrant_client()` creates
a Qdrant client using your HTTPS URL and database key.

The CLI uses `Path(__file__)` to find the project folder, so its `Data`,
settings, prompt and evaluation paths do not depend on the terminal's
current directory. `Config/Pipinstallation.py` is an earlier standalone
setup example; it is not called by the CLI.

## 3. Ingestion: files to Qdrant

`pipeline.ingest(data_dir, qdrant_client, client, settings)` performs:

1. Select supported files in `Data`: PDF, DOCX, HTML/HTM, Markdown and TXT.
   `parse_document()` dispatches to the matching parser. PDF extraction
   requires selectable text, not an image-only scan.
2. `detect_pii()` identifies a few patterns across the entire document.
   `redact_pii()` replaces matches before splitting, preventing a chunk
   boundary from splitting a matched value. The source documents remain
   unchanged.
3. `chunk_recursive()` prefers paragraph, line, sentence and word separators,
   with a hard split for long pieces. `chunk_target` and `chunk_max` are
   character counts, not token counts; there is no overlap. The MP2 profile
   uses `chunk_story()` to recognize standalone story section headings and
   attach titles and sections to the chunks.
4. Each chunk gets a deterministic UUID derived from its filename, position
   and redacted text, plus `source`, `doc_type`, `chunk_number`, and `text`.
   `embed_texts()` sends batches of up to 50 texts to OpenAI using the
   configured embedding model. The same text and location produce the same ID.
5. `qdrant.save_chunks()` creates a new physical Qdrant collection using the
   actual embedding dimension and cosine distance. It upserts points with the
   UUID as ID, vector as embedding, and redacted text/metadata/model name as
   payload. Once all writes complete, it switches `qdrant_collection` as an
   alias to the new collection.

The alias names the **active snapshot**, not the physical collection name.
This keeps old data active if embedding or a staged upsert fails. The snapshot
contains only current files, so edited and deleted sources disappear from
active retrieval. Old and failed collections are retained, consume space and
may contain information removed from the current documents:
inspect the alias and manually clean up only confirmed unused collections.
An alias-switch timeout is ambiguous: the switch may have happened. Check the
dashboard before deleting anything or retrying. Do not run ingestions in
parallel or share this alias with another application.

If a physical collection already has the configured alias name, the code
stops rather than replacing it. Pick a unique alias. A changed embedding
model needs re-ingestion; stored model metadata is checked when loading.

## 4. Asking: question to cited answer

1. `qdrant.load_chunks()` resolves the active alias to its concrete
   collection, then scrolls its payloads in pages. The returned dictionary
   keeps the Qdrant client, concrete collection name, and chunk payloads.
   Pinning the name keeps the BM25 corpus and dense search on the same
   snapshot even if an alias changes later.
2. `guardrails.check_question()` rejects empty or overly long questions,
   blocks some obvious instruction-override and secret-revelation patterns,
   and redacts detected PII. These checks are deliberately limited.
3. `retrieval.retrieve()` sends the redacted question to OpenAI for an
   embedding and calls Qdrant `query_points()` on the pinned collection.
   Qdrant returns the best dense/cosine matches above `min_dense_score`.
4. `tokenize()` and `bm25_scores()` calculate lexical BM25 scores from the
   loaded redacted chunk text. This is rebuilt in memory on every `ask` or
   `validate` process and is not a separate stored BM25 index. Both rankings
   are combined by reciprocal rank fusion. `candidate_k`, `top_k` and
   `rrf_k` control the sizes and fusion. Loading all payloads and recomputing
   BM25 suits small datasets, not large-scale production.
5. `answer.answer_question()` loads `prompts/system.txt` and
   `prompts/answer.txt`, inserts numbered excerpts and the redacted question,
   and calls the configured OpenAI chat model. Output is redacted again.
   An answer without valid numbered citations becomes the refusal message.
   Valid numbers map to the actual retrieved source filename and chunk number,
   which `show_answer()` prints.

The system prompt treats excerpts as untrusted and asks the model to refuse
unsupported questions. Citation-number validation only checks that the
number exists; it cannot prove that the cited text supports the claim.
Lexical matches can still retrieve irrelevant content even when dense scores
are low. A loaded snapshot is not refreshed within an interactive `ask`
session; start a new session after re-ingestion. Do not delete the old
collection while a session is still using it.

## 5. Settings and credentials

`Config/settings.yml` contains `chunk_target`, `chunk_max`, `top_k`,
`candidate_k`, `rrf_k`, `min_dense_score`, `embedding_model`,
`chat_model` and `qdrant_collection`. The default OpenAI models match the
course's `text-embedding-3-small` and `gpt-4o-mini` examples. The Qdrant
collection value is an alias; use a unique name dedicated to this project.

If Vocareum supplies `OPENAI_API_KEY` in the process environment, `OpenAI()`
uses it automatically, as in the course notebooks. Otherwise it can be set
privately in `.env`. Put `QDRANT_URL` and `QDRANT_API_KEY` in the private
Vocareum `.env` or environment. None belong in source, screenshots or
submitted files. Existing environment variables take precedence over `.env`.
Qdrant requires HTTPS and permissions to create and write collections
and aliases. OpenAI calls can incur charges. Qdrant free-tier limits and
inactivity rules are linked in the operating guide.

## 6. Evaluation

`eval/goldenset.json` contains five answerable questions across the three
sample documents, plus one out-of-scope question. `eval/mp2_goldenset.json`
contains the two course predefined questions. MP2 evaluation also reads three
learner entries from `data/learner_questions.jsonl`; those initially contain
suggested drafts, not learner-authored work. Replace them with your own and
follow the case-sensitive folder setup in `Vocareum-Guide.md`. Each answerable case has
`expected_sources` and `expected_terms`. MP2 citations include the detected
section and filename, but heading detection is a simple heuristic.

`evaluate()` invokes the same answer flow and prints each result, then:

- **Hit@K:** fraction of answerable questions with an expected source in the
  retrieved results. **Recall@K:** fraction of expected sources found.
- **Precision@K:** fraction of unique retrieved sources that are expected.
  **MRR@K:** average reciprocal rank of the first expected source.
- **Expected terms, optional expected facts and expected source cited:** literal
  term/fact and citation checks; different correct wording can fail and
  unsupported answers can pass.
- **Out-of-scope refusal:** whether the single negative case was refused.
- **PII precision and recall:** a very small synthetic, type-level pattern
  test; it is not a comprehensive privacy or entity-span evaluation.
- **Average time:** average end-to-end question time, including network calls.

The metrics are source-level, not a proof of chunk relevance, faithfulness,
or real-world quality. Expand the golden set and review answers manually.

## 7. Known limitations

- Regex redaction misses names and many formats; filenames and vectors can
  also be sensitive. The guardrail is not reliable prompt-injection protection.
- Uploaded data leaves your environment for OpenAI and Qdrant; use only data
  you are authorized to send, and follow your organization's retention rules.
- The HR PDF is marked draft. Answers are not legal or HR advice.
- Old Qdrant snapshots remain until manually deleted. Free capacity and
  inactivity can affect availability; back up data as appropriate.
- No production access control, distributed locking, comprehensive audit
  logging, reranking, OCR, or automatic semantic faithfulness assessment.
- The offline tests use fake OpenAI responses and local Qdrant, not your Cloud
  cluster. Cloud credentials, network permissions and actual model quality
  must be verified by you after setup.
