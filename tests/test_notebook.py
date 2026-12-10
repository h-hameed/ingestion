import contextlib
import io
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from qdrant_client import QdrantClient


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "MP2_End_to_End.ipynb"


class FakeOpenAI:
    def __init__(self):
        self.embeddings = SimpleNamespace(create=self.embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.answer))

    def embed(self, model, input):
        return SimpleNamespace(data=[
            SimpleNamespace(index=index, embedding=[1.0, 0.0])
            for index in range(len(input))
        ])

    def answer(self, **kwargs):
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="Example answer [1]."))
        ])


class NotebookTests(unittest.TestCase):
    def setUp(self):
        self.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))

    def run_cells(self, live):
        namespace = {"__name__": "__main__"}
        output = io.StringIO()
        with contextlib.closing(QdrantClient(":memory:")) as qdrant:
            with patch("src.ingestion.embedding.make_client", return_value=FakeOpenAI()) as openai, \
                 patch("src.ingestion.vectorstore.qdrant.make_qdrant_client", return_value=qdrant) as cloud, \
                 patch("dotenv.load_dotenv") as dotenv, contextlib.redirect_stdout(output):
                for index, cell in enumerate(self.notebook["cells"]):
                    if cell["cell_type"] != "code":
                        continue
                    source = cell["source"]
                    exec(compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec"), namespace)
                    if "RUN_LIVE = False" in source:
                        namespace["RUN_LIVE"] = live
                self.assertEqual(openai.call_count, int(live))
                self.assertEqual(cloud.call_count, int(live))
                self.assertEqual(dotenv.call_count, int(live))
        return output.getvalue()

    def test_notebook_structure_and_safe_offline_cells(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(self.notebook["nbformat_minor"], 4)
        for cell in self.notebook["cells"]:
            self.assertIn(cell["cell_type"], ("markdown", "code"))
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
                self.assertTrue(set(cell["metadata"]["tags"]) & {"offline", "live"})
        output = self.run_cells(live=False)
        self.assertIn("no Qdrant snapshot created", output)
        self.assertIn("no golden-set API calls made", output)

    def test_live_cells_with_fake_openai_and_local_qdrant(self):
        output = self.run_cells(live=True)
        self.assertIn("Published chunks:", output)
        self.assertIn("Loaded chunk payloads:", output)
        self.assertIn("Example answer [1].", output)
        self.assertIn("Hit@K:", output)


if __name__ == "__main__":
    unittest.main()
