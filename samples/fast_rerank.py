"""Measure what each reranker costs on your hardware, then pick one.

Runs locally with no services:
    python samples/fast_rerank.py

Optional, to add the ONNX cross-encoder (pip install "fabric-search[rerank]"):
    FVS_CE_MODEL=/lakehouse/default/Files/models/minilm-l6/model_int8.onnx \
    FVS_CE_TOKENIZER=/lakehouse/default/Files/models/minilm-l6/tokenizer.json python samples/fast_rerank.py

Optional, to compare with a chat model (Azure OpenAI chat deployment, Entra auth):
    FVS_AOAI=https://<resource>.openai.azure.com FVS_AOAI_CHAT=gpt-4o-mini python samples/fast_rerank.py
"""
import os
import random
import statistics
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
warnings.filterwarnings("ignore", category=UserWarning)

from fabric_search.rerankers import CachedReranker, CascadeReranker, FeatureReranker, OnnxCrossEncoder

QUERY = "how does snow affect solar panel efficiency in winter"
TOPICS = ["solar panel efficiency winter snow daylight", "wind turbine maintenance summer",
          "battery storage cost per kilowatt hour", "grid connection permits spain"]
rnd = random.Random(3)
FILLER = [f"word{i}" for i in range(2000)]


def passage(topic: str, words: int = 200) -> str:
    body = [rnd.choice(FILLER) for _ in range(words)]
    at = rnd.randrange(0, words - 10)
    body[at:at] = topic.split()
    return " ".join(body)


PASSAGES = [passage(TOPICS[i % len(TOPICS)]) for i in range(50)]   # 50 passages of about 200 words


def bench(name, fn, runs=20):
    fn()                                                  # warm-up (model load, caches)
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        fn()
        t.append((time.perf_counter() - s) * 1000)
    print(f"{name:<44} p50 {statistics.median(t):8.2f} ms   p95 {sorted(t)[int(0.95 * (len(t) - 1))]:8.2f} ms")


def main():
    print(f"50 passages x ~200 words, query: {QUERY!r}\n")
    feat = FeatureReranker()
    bench("FeatureReranker (50)", lambda: feat.score(QUERY, PASSAGES))
    cached = CachedReranker(FeatureReranker())
    bench("CachedReranker(FeatureReranker) repeat query", lambda: cached.score(QUERY, PASSAGES))

    stages = [(FeatureReranker(), 50)]
    ce = None
    if os.environ.get("FVS_CE_MODEL") and os.environ.get("FVS_CE_TOKENIZER"):
        ce = OnnxCrossEncoder(os.environ["FVS_CE_MODEL"], os.environ["FVS_CE_TOKENIZER"], max_length=256)
        bench("OnnxCrossEncoder (50, 256 tokens)", lambda: ce.score(QUERY, PASSAGES), runs=10)
        ce128 = OnnxCrossEncoder(os.environ["FVS_CE_MODEL"], os.environ["FVS_CE_TOKENIZER"], max_length=128,
                                 passage_words=90)
        bench("OnnxCrossEncoder (20, 128 tokens, trimmed)", lambda: ce128.score(QUERY, PASSAGES[:20]), runs=10)
        stages.append((ce128, 20))
    else:
        print("(set FVS_CE_MODEL and FVS_CE_TOKENIZER to time the ONNX cross-encoder)")

    if os.environ.get("FVS_AOAI") and os.environ.get("FVS_AOAI_CHAT"):
        from fabric_search import SearchClient
        from fabric_search.identity import default_credential
        from fabric_search.indexes import RerankerOptions, SearchableField, SearchIndex, SemanticConfiguration, SimpleField

        def judge(**options):
            """Search time over 50 passages held in memory: almost all of it is the chat model."""
            index = SearchIndex(name="bench", fields=[SimpleField(name="id", type="Edm.String", key=True),
                                                      SearchableField(name="text")],
                                semantic_configurations=[SemanticConfiguration(content_fields=["text"], reranker=RerankerOptions(
                                    kind="azureOpenAIChat", endpoint=os.environ["FVS_AOAI"],
                                    deployment=os.environ["FVS_AOAI_CHAT"], **options))])
            client = SearchClient.from_documents(index, [{"id": str(i), "text": p} for i, p in enumerate(PASSAGES)],
                                                 credential=default_credential())
            return lambda: list(client.search(QUERY, query_type="semantic", top=10))
        bench("chat model (50, one call)", judge(), runs=5)
        bench("chat model (50, 5 parallel calls, trimmed)", judge(parallel_requests=5, passage_words=120), runs=5)
    else:
        print("(set FVS_AOAI and FVS_AOAI_CHAT to time a chat model)")

    if len(stages) > 1:
        cascade = CascadeReranker(stages, early_exit_margin=1.0)
        bench("CascadeReranker " + " -> ".join(str(w) for _, w in stages), lambda: cascade.rank(QUERY, PASSAGES), runs=10)
        print("last cascade trace:", cascade.last_trace)

    _, order = feat.rank(QUERY, PASSAGES)
    top = [PASSAGES[i] for i in order[:4]]
    ok = sum("solar" in p for p in top)
    print(f"\nFeatureReranker top 4: {ok}/4 are about solar panels in winter")


if __name__ == "__main__":
    main()
