"""Spark helpers shared by the Lakehouse and Eventhouse stores.

Assignment runs on the executors with mapInPandas, so the driver never holds the
full table: only the centroids (nlist x d floats) are broadcast. Executors use
the same NumPy vector normalization as the core package.
"""
from __future__ import annotations

import json

import numpy as np

from ..vectors import l2_normalize

INDEX_SCHEMA = "id string, cluster_id int, embedding array<float>, indexed_at timestamp"


def enable_arrow(spark) -> bool:
    """Turn on Arrow for Spark-to-pandas transfers (with the non-Arrow fallback kept on).

    Fabric runtimes usually have it on already; this makes it explicit, because without
    Arrow a vector column is serialised row by row through pickling, which is several
    times slower for array<float> columns. Returns False if the session refuses the setting.
    """
    try:
        conf = spark.conf
        if str(conf.get("spark.sql.execution.arrow.pyspark.enabled", "false")).lower() != "true":
            conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
        conf.set("spark.sql.execution.arrow.pyspark.fallback.enabled", "true")
        return True
    except Exception:  # noqa: BLE001 - a locked-down session config is not fatal
        return False


def to_pandas(df):
    """df.toPandas() with Arrow enabled on the DataFrame's session."""
    spark = getattr(df, "sparkSession", None) or getattr(df, "sql_ctx", None)
    spark = getattr(spark, "sparkSession", spark)
    if spark is not None and not getattr(spark, "_fvs_arrow", False):
        enable_arrow(spark)
        try:
            spark._fvs_arrow = True
        except Exception:  # noqa: BLE001
            pass
    return df.toPandas()


def _to_vec(v):
    if v is None:
        return None
    try:
        if isinstance(v, str):               # Kusto dynamic columns arrive as JSON text
            v = json.loads(v)
        return np.asarray(v, dtype="float32")
    except (TypeError, ValueError):          # not numbers: treated like any other invalid vector
        return None


def _valid_vector(v, shape, metric):
    return (v is not None and v.shape == shape and np.isfinite(v).all()
            and (metric != "cosine" or np.any(v != 0)))


def assign_dataframe(spark, df, centroids: np.ndarray, metric: str = "cosine",
                     id_col: str = "id", vec_col: str = "embedding", dim: int = None, *, source_order=False):
    """df(id, embedding) -> df(id, cluster_id, embedding [normalised for cosine], indexed_at)."""
    bc = spark.sparkContext.broadcast(np.asarray(centroids, dtype="float32"))
    d = dim or int(centroids.shape[1])

    def fn(batches):
        import datetime as _dt
        import numpy as _np
        import pandas as _pd
        c = bc.value
        c_sq = (c * c).sum(1) if metric != "cosine" else None
        for pdf in batches:
            if len(pdf) == 0:
                continue
            vecs = [_to_vec(v) for v in pdf[vec_col].values]
            keep = _np.array([_valid_vector(v, (d,), metric) for v in vecs])
            if not keep.any():
                continue
            x = _np.vstack([v for v, k in zip(vecs, keep) if k]).astype("float32")
            if metric == "cosine":
                x = l2_normalize(x)
                lab = _np.argmax(x @ c.T, axis=1)
            else:
                lab = _np.argmin((x * x).sum(1, keepdims=True) + c_sq[None, :] - 2 * (x @ c.T), axis=1)
            now = _dt.datetime.now(_dt.timezone.utc)
            data = {"id": pdf[id_col].astype(str).values[keep], "cluster_id": lab.astype("int32"),
                    "embedding": list(x), "indexed_at": [now] * len(x)}
            if source_order:
                data["source_at"] = pdf["source_at"].values[keep]
            yield _pd.DataFrame(data)

    cols = [df[id_col].cast("string").alias(id_col), df[vec_col]]
    if source_order:
        cols.append(df["source_at"])
    return df.select(*cols).mapInPandas(fn, INDEX_SCHEMA + (", source_at string" if source_order else ""))


def score_dataframe(spark, df, query: np.ndarray, k: int, metric: str = "cosine", vec_col: str = "embedding",
                    normalize_rows: bool = False, normalize_col: str = None, keep_col: str = None):
    """Exact top-k of query against df(id, embedding) computed on executors; returns pandas DataFrame.

    normalize_col: name of a boolean column marking raw vectors requiring scale-safe normalization
    (lets stored unit vectors and raw source vectors be scored in one job).
    keep_col: a string column passed through to the result (for example "source")."""
    import pandas as pd
    q = np.asarray(query, dtype="float32")
    if q.ndim != 1 or not _valid_vector(q, q.shape, metric):
        raise ValueError("query must be one finite vector (nonzero for cosine)")
    if metric == "cosine":
        q = l2_normalize(q)
    bq = spark.sparkContext.broadcast(q)

    def fn(batches):
        import numpy as _np
        import pandas as _pd
        qq = bq.value
        for pdf in batches:
            if len(pdf) == 0:
                continue
            vecs = [_to_vec(v) for v in pdf[vec_col].values]
            ok = _np.array([_valid_vector(v, qq.shape, metric) for v in vecs])
            if not ok.any():
                continue
            x = _np.vstack([v for v, o in zip(vecs, ok) if o])
            if metric == "cosine":
                if normalize_col is not None:
                    per_row = pdf[normalize_col].values[ok].astype(bool)
                    x[per_row] = l2_normalize(x[per_row])
                elif normalize_rows:
                    x = l2_normalize(x)
                s = x @ qq
            else:
                s = -((x - qq) ** 2).sum(1)
            top = _np.argsort(-s)[:k]
            part = {"id": pdf["id"].astype(str).values[ok][top], "score": s[top].astype("float64")}
            if keep_col is not None:
                part[keep_col] = pdf[keep_col].astype(str).values[ok][top]
            yield _pd.DataFrame(part)

    cols = [df["id"].cast("string").alias("id"), df[vec_col]]
    schema = "id string, score double"
    if normalize_col is not None:
        cols.append(df[normalize_col])
    if keep_col is not None:
        cols.append(df[keep_col])
        schema += f", {keep_col} string"
    out = df.select(*cols).mapInPandas(fn, schema)
    pdf = to_pandas(out.orderBy(out.score.desc()).limit(k))
    return pdf if len(pdf) else pd.DataFrame(columns=["id", "score"] + ([keep_col] if keep_col else []))


def collect_vectors(pdf, vec_col="embedding"):
    return np.vstack([_to_vec(v) for v in pdf[vec_col].values]).astype("float32") if len(pdf) else np.zeros((0, 0), "float32")


def collect_sample(pdf, vec_col="embedding"):
    """(row mask, matrix) of a source sample. Rows that are not vectors of the most common length are
    left out, so one malformed source row cannot stop training or the health check."""
    vecs = [_to_vec(v) for v in pdf[vec_col].values]
    dims = [v.shape[0] if v is not None and v.ndim == 1 else 0 for v in vecs]
    counts = np.bincount(dims, minlength=1) if dims else np.zeros(1, "int64")
    counts[0] = 0
    keep = np.asarray(dims, dtype="int64") == int(counts.argmax()) if counts.any() else np.zeros(len(dims), bool)
    if not keep.any():
        return keep, np.zeros((0, 0), "float32")
    return keep, np.vstack([v for v, k in zip(vecs, keep) if k]).astype("float32")
