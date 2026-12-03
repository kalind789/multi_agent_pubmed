import json

from pubmed_cove import ingest


class FakeCollection:
    def __init__(self, n):
        self.n = n

    def count(self):
        return self.n


class FakeChroma:
    instances: list = []

    def __init__(self, collection_name, embedding_function, persist_directory):
        self.collection_name = collection_name
        self.added = []
        self._collection = FakeCollection(0)
        FakeChroma.instances.append(self)

    def add_documents(self, documents):
        self.added.extend(documents)
        self._collection.n = len(documents)


def _patch(monkeypatch, dataset):
    FakeChroma.instances.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setattr(ingest, "Chroma", FakeChroma)
    monkeypatch.setattr(ingest, "OpenAIEmbeddings", lambda **kw: object())
    calls = []

    def fake_load(*a, **kw):
        calls.append((a, kw))
        return dataset

    monkeypatch.setattr(ingest, "load_dataset", fake_load)
    return calls


DATASET = [
    {"pubid": 7, "context": {"contexts": ["intro", "results"], "labels": ["BACKGROUND", "RESULTS"]}}
]


def test_cold_build_then_warm_cache(monkeypatch, tmp_path):
    calls = _patch(monkeypatch, DATASET)
    store, parents = ingest.load_data_and_store(
        "tok", sample_size=1, persist_directory=str(tmp_path)
    )
    assert parents == {"7": {"content": "intro results"}}
    assert store.collection_name.endswith("_1")
    assert [d.metadata["pubid"] for d in store.added] == [7, 7]
    assert json.loads((tmp_path / "parent_dict_1.json").read_text()) == parents
    assert len(calls) == 1

    # Warm cache: collection populated and parent file exists -> no dataset download
    orig_init = FakeChroma.__init__

    def warm_init(self, *a, **kw):
        orig_init(self, *a, **kw)
        self._collection.n = 2

    monkeypatch.setattr(FakeChroma, "__init__", warm_init)
    _, parents2 = ingest.load_data_and_store("tok", sample_size=1, persist_directory=str(tmp_path))
    assert parents2 == parents
    assert len(calls) == 1
