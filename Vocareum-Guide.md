
# Vocareum operating and submission guide

## 1. Open the project


```bash
cd /voc/work/Ingestion-pipeline
ls
```

This is an example path; use the approved workspace path provided by your lab.

## 2. Install the requirements

In the terminal, from the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```


## 3. Create a Qdrant Cloud free cluster



According to [Qdrant's free-cluster documentation](https://qdrant.tech/documentation/cloud/create-cluster/),
the free tier is for testing: one shared node, 1 GB RAM and 4 GB disk;
unused clusters are suspended after one week and deleted after four weeks
of inactivity unless reactivated. Features and pricing may change.

## 4. Set your keys

The course notebooks use `load_dotenv()` followed by `OpenAI()`. The
OpenAI client reads `OPENAI_API_KEY` from the process environment. If
Vocareum provides this variable, the project uses it automatically: you do
not need to copy the OpenAI key into `.env`. Availability depends on your
lab; the project cannot supply the key itself.

Create a private `.env` **inside the project folder in Vocareum**, beside
`mp2_rag.py`. Do not upload your local `.env`. From that folder run:

```bash
if [ ! -e .env ]; then cp .env.example .env; fi
```

This preserves an existing `.env`. Open the Vocareum copy in the workspace
editor, replace the Qdrant placeholders and save it:

```text
QDRANT_URL=https://your-qdrant-cluster-endpoint
QDRANT_API_KEY=your_qdrant_api_key
```

If your lab does not supply `OPENAI_API_KEY`, also add it privately to `.env`.
Existing environment variables take precedence. Restart the notebook kernel
after changing `.env`. Never submit or share `.env`.

The course's client pattern is:

```python
from openai import OpenAI
client = OpenAI()
```


## 5. Ingest your documents

Choose the **MP2 stories** or your **original documents**. The stories were
copied from the supplied learner corpus into `Data/mp2_corpus`; your original
`Data` files are unchanged. The two profiles use separate Qdrant aliases in
`Config/settings.yml`. Never set those aliases to the same value.

For the learner stories, complete the one-time `data` folder setup in the
submission checklist below before running MP2 validation:

```bash
python mp2_rag.py ingest --profile mp2
python mp2_rag.py ask --profile mp2
python mp2_rag.py validate --profile mp2
```

For the original HR and IT documents, omit `--profile mp2`:

Place supported documents in `Data` and run:

```bash
python mp2_rag.py ingest
```

You should see a chunk count and number of PII pattern matches for each
document, a staged collection name, and `Saved ... chunks to Qdrant alias`.
Ingest again after changing documents or the embedding model. A new complete
collection is uploaded before the alias is switched. Deleted or changed
documents therefore disappear from the active index, not from older
collections. The alias and its data persist in your Qdrant cluster.

Old and failed staged collections are **not deleted automatically** and use
free-tier capacity and may contain information removed from the current data.
In the Qdrant dashboard, check which collection the alias
currently points to and wait for any active queries to finish before manually
deleting only confirmed old or failed collections. Never delete the active
collection. If alias switching times out, inspect the alias first: the server
may have completed the switch. Do not run two ingestions concurrently.

## 6. Ask a question

```bash
python mp2_rag.py ask "How quickly should a security incident be reported?"
```

An answer should show numbered citations such as `[1]`, followed by the
corresponding filename and chunk number. If the documents do not provide
enough information, the intended response is
`I cannot answer from the available documents.`

For several questions, run `python mp2_rag.py ask`, type a question at the
prompt, then type `quit` to exit. The HR policy in the sample data is a draft.

## 7. Run the golden-set checks

```bash
python mp2_rag.py validate
```

For MP2, validation combines two predefined questions in
`eval/mp2_goldenset.json` with exactly three entries from
`data/learner_questions.jsonl`. The default command reads `eval/goldenset.json`.
Each prints answers, source
citations, source Hit@K, Recall@K, Precision@K, MRR@K, expected-term and
citation checks, refusal checks, a small PII smoke test, and average time.
Results depend on the model and data. Read the answers and citations: these
simple checks do not prove an answer is correct or private.

### MP2 submission checklist

1. On a case-sensitive Vocareum system, the original project folder is named
   `Data`, but the required submission path is lowercase `data`. After uploading
   the project, run this **once** from the project root:

   ```bash
   mkdir -p data
   if [ ! -e data/learner_questions.jsonl ]; then
       cp Data/learner_questions.jsonl data/learner_questions.jsonl
   fi
   ```

   Do not copy again after editing: on Vocareum, the lowercase file is the
   source of truth. On Windows, `data` and `Data` refer to the same folder.
2. Open `data/learner_questions.jsonl`. Its three entries are **suggested
   drafts**, not questions claimed to be yours. Rewrite them yourself across
   at least two stories, including a harder question. Keep one valid JSON
   object per line, with unique `id`, `question`, `expected_source` and
   nonempty `expected_facts` fields. Update the source and facts to match each
   question; literal fact matches are only rough checks.
3. Configure credentials privately and run `python mp2_rag.py ingest --profile mp2`
   if the current corpus has not been ingested. Ingestion sends data to OpenAI
   and Qdrant and can incur costs.
4. When authorized, run:

   ```bash
   python mp2_rag.py validate --profile mp2 --save
   ```

   This makes the usual five validation answer calls, not a second set of
   calls. It replaces `mp2_validation.txt` with the printed evaluation and
   `mp2_qa_results.md` with the same five answers and their actual citations.
   Existing files are overwritten; save a separate copy first if needed.
   Without `--save`, validation does not write these artifacts.
5. Read each answer against its cited story and section. Inspect the metrics
   and remove sensitive information before sharing. They are not a guarantee
   of correctness or privacy.
6. Fill in `mp2_reflection.md` yourself with actual observations: what worked,
   what did not, what you would change, and one surprise. Submit your reviewed
   question file, real validation and Q&A output, reflection, and other files
   required by your instructor. Do not submit `.env`, keys or mock results.

To run the offline tests without API calls:

```bash
python -m unittest discover -s tests -v
```

## Common problems

| Problem | What to check |
| --- | --- |
| `No such file` for `mp2_rag.py` or `requirements.txt` | Use `pwd` and `ls`, then `cd` into the folder containing those files. |
| `No module named ...` | Activate the Python environment and run the install command in step 2. |
| `Set OPENAI_API_KEY ...` or an authentication error | Check the environment variable or `.env` privately; do not print or share the key. Verify it is valid for your account. |
| Qdrant configuration, authentication or connection error | Check `QDRANT_URL`, `QDRANT_API_KEY`, cluster status, key permissions and network access. No local-store fallback is used. |
| `No Qdrant index found` | Run `python mp2_rag.py ingest` first, using the same cluster and `qdrant_collection`. |
| An existing collection uses the alias name | Pick a different `qdrant_collection` value; the code will not replace that collection. |
| No text found in a PDF | Scanned PDFs require OCR or a text-based copy. |
| Incorrect answer or refusal | Check the source text and citations. Review the golden results; these guardrails are not guarantees. |

The older JSON store files are retained for reference but are not used by
the commands. FAISS is a placeholder. No real cloud connection was tested
when this guide was prepared.
