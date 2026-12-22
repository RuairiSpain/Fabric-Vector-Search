# 3. Filters and filter modes

## 3.1 Syntax

Filters use an OData subset, the same style as an Azure AI Search `$filter`:

```text
category eq 'news' and year ge 2024
not (status eq 'draft') or rating gt 4.5
search.in(region, 'emea,apac')            search.in(tag, 'a,b|c', '|')
published_at ge 2026-01-01T00:00:00Z      author ne null
```

**Operators:**
- comparisons: `eq ne gt ge lt le`
- logic: `and or not`, with `( )`
- `search.in(field, 'v1,v2'[, 'sep'])`

**Literal values:**
- `'text'` (write `''` for a single quote)
- integers and decimals
- `true` / `false`
- `null`
- ISO-8601 date-times with `Z` or an offset

You can build the same filter in code, which is safer when the values come from users:

```python
from fabric_vecsearch.preview import field
f = (field("category") == "news") & (field("year") >= 2024) & ~field("status").isin(["draft"])
```

**Safety:**
- Field names must match `[A-Za-z_][A-Za-z0-9_]*` and appear in the profile's `filterable_fields`.
- String values are escaped for the target language.
- A filter therefore cannot inject Spark SQL or KQL. Tests cover quote and comment injection.

## 3.2 Null semantics

These follow SQL and KQL behaviour, which also matches AI Search for `ne`:

| Filter | Result for a row whose value is null |
|---|---|
| `x gt 1` (any ordering comparison) | false |
| `x eq 'a'` | false |
| `x ne 'a'` | **true** |
| `x eq null` / `x ne null` | Tests for null / not null |

## 3.3 Filter modes

| Mode | How it runs | Results | Best for |
|---|---|---|---|
| `preFilter` (default) | The filter is applied **inside** the probed IVF lists. The planner widens nprobe for selective filters and scans small filtered sets exactly. | Always k when k rows pass the filter | Correctness. The default for apps and agents. |
| `postFilter` | Approximate top k × `post_filter_overfetch`, then filter | Can be fewer than k | Broad filters (most rows pass) where latency matters |
| `strictPostFilter` | Filter only the final top k | Often fewer than k | Cheapest. Dashboards where "some results" is enough. |

In Eventhouse notebooks, each filtered, non-exhaustive `postFilter` vector leg allows at most
50,000 intermediate candidates, including when no usable watermark is available and ranking falls
back to exact search. The limit applies to effective k × `post_filter_overfetch`; for a single
vector-only query, `skip + top` can raise k above `k_nearest`. A larger cut is rejected before
ranking or filtering, not silently reduced.

### The preFilter planner

```text
n_f = rows passing the filter (cached for count_cache_seconds)
selectivity = n_f / total rows
if n_f == 0                                   -> empty result, no vector work
elif n_f <= exact_max_rows or selectivity < min_selectivity
                                              -> exact scan of the filtered rows (recall 1.0)
else nprobe' = min(nlist, ceil(nprobe x min(max_nprobe_boost, 1/sqrt(selectivity))))
     IVF search with the filter applied in the probed lists
     if fewer than k hits: double nprobe' until k hits or nprobe' = nlist
```

**Why `1/sqrt(selectivity)`?** With a filter that is independent of the vectors, the filtered nearest
neighbours are spread over more lists than the unfiltered ones. A linear boost (`1/selectivity`) would
scan almost everything for selective filters, which is the job of the exact path. The square root is a
middle ground, capped by `max_nprobe_boost`. Validate it on your own data with notebook 05.

**Measured on the test corpus** (6,000 rows, 48 dimensions, 64 lists, nprobe 8; the filter keeps about
25% of rows; 20 queries; IVF path forced):

| Mode | Recall@10 vs exact filtered | Queries returning < 10 |
|---|---|---|
| preFilter | 1.000 | 0% |
| postFilter (5× overfetch) | 0.945 | 35% |
| strictPostFilter | 0.245 | 100% |

## 3.4 Admin thresholds (`FilterTuning`)

| Setting | Default | Raise it when | Lower it when |
|---|---|---|---|
| `exact_max_rows` | 20,000 | Exact scans are cheap (Eventhouse, in-memory) | Lakehouse exact scans are slow |
| `min_selectivity` | 0.01 | Selective filters show low recall | Exact scans dominate latency |
| `max_nprobe_boost` | 8.0 | preFilter recall is low on mid-selectivity filters | p95 latency is too high |
| `post_filter_overfetch` | 5 | postFilter returns too few results | postFilter latency is too high |
| `count_cache_seconds` | 300 | Filters repeat and data changes slowly | Counts must reflect fresh ingestion |

## 3.5 How filters are pushed down

- **Lakehouse:** the probed index rows are reduced with a `LEFT SEMI JOIN` against
  `source WHERE <filter>`. Partitioning or Z-ordering the source on common filter columns lets Delta
  skip files. The freshness tail (unindexed rows) is filtered the same way.
- **Eventhouse:** the query uses `let allowed = materialize(Source | where <filter> | project id)` and
  then `join kind=leftsemi` inside the probed lists. The tail is filtered with `where`.
- **Memory:** a boolean mask over the metadata DataFrame.

**Spark time zones:** datetime literals are written as UTC `TIMESTAMP` values. Keep the Spark session
time zone at UTC (the Fabric default) or store timestamps in UTC.
