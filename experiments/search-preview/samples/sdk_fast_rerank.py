"""Dedicated rerankers: measure what each one costs on YOUR hardware, then pick one.

Runs locally with no services:
    python samples/sdk_fast_rerank.py

Optional, to add the ONNX cross-encoder (pip install "fabric-vecsearch-preview[rerank]"):
    FVS_CE_MODEL=/lakehouse/default/Files/models/minilm-l6/model_int8.onnx \
    FVS_CE_TOKENIZER=/lakehouse/default/Files/models/minilm-l6/tokenizer.json python samples/sdk_fast_rerank.py

Optional, to compare with the LLM judge (Azure OpenAI chat deployment, Entra auth):
    FVS_AOAI=https://<resource>.openai.azure.com FVS_AOAI_CHAT=gpt-4o-mini python samples/sdk_fast_rerank.py
"""
import os
import random
import statistics
import sys
import time
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
warnings.filterwarnings("ignore", category=UserWarning)

from fabric_vecsearch.preview.documents.rerankers import (CachedReranker, CascadeReranker,  # noqa: E402
                                                          FeatureReranker, OnnxCrossEncoder)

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
        from fabric_vecsearch.preview.documents._ai import SemanticReranker, wrap_credential
        from fabric_vecsearch.preview.documents._http import HttpPipeline
        from fabric_vecsearch.preview.documents.credentials import default_credential
        from fabric_vecsearch.preview.documents.indexes.models import FabricRerankerParameters
        sr = SemanticReranker(HttpPipeline(), wrap_credential(default_credential()))
        one = FabricRerankerParameters(resource_url=os.environ["FVS_AOAI"], deployment_name=os.environ["FVS_AOAI_CHAT"])
        par = FabricRerankerParameters(resource_url=os.environ["FVS_AOAI"], deployment_name=os.environ["FVS_AOAI_CHAT"],
                                       parallel_requests=5, passage_words=120)
        bench("LLM judge (50, one call)", lambda: sr.score(QUERY, PASSAGES, one), runs=5)
        bench("LLM judge (50, 5 parallel calls, trimmed)", lambda: sr.score(QUERY, PASSAGES, par), runs=5)
        llm = sr.build(FabricRerankerParameters(resource_url=os.environ["FVS_AOAI"],
                                                deployment_name=os.environ["FVS_AOAI_CHAT"], window=5))
        stages.append((llm, 5))
    else:
        print("(set FVS_AOAI and FVS_AOAI_CHAT to time the LLM judge)")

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
