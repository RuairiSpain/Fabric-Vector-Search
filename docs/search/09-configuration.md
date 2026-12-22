# 9. Configuration

This guide is for indexes over a table you already have. `create_index_from_table` derives the fields, the data
source, the skills and the search defaults from the names of a few columns and these options.

```python
index = indexes.create_index_from_table(
    "support_articles", key="article_id", text="body", title="headline", filters=["category", "published_at"],
    options={"source": {"delete_column": "is_deleted"}, "search": {"top": 5}})
indexes.build_index(index.name)
```

| Argument | Meaning |
|---|---|
| `table`, `key`, `text` | source table, unique row id, the column that is embedded and searched |
| `title` | searched, and read first by the reranker |
| `filters` | columns to filter, sort and count; their types are read from the table |
| `columns` | returned only |
| `searchable` | more columns for keyword search |

It creates `support_articles_search` with the vector field `body_vector`. With chunking the key is `chunk_id`, and
`article_id` holds the key of the row. Characters of column names other than letters, digits and `_` become `_`.

## Options

A dictionary, JSON text or the path of a `.json` or `.jsonc` file. Unknown names are refused with a suggestion.

| Option | Default | Meaning |
|---|---|---|
| `source.type` | `lakehouse` | `lakehouse` (Delta table through OneLake) or `eventhouse` (KQL table) |
| `source.workspace` | the notebook's workspace | Lakehouse workspace id or name |
| `source.lakehouse` | the notebook's default lakehouse | Lakehouse id or name |
| `source.delete_column` | none | Soft-delete flag column. Rows with `delete_marker` are left out of the index. |
| `source.delete_marker` | `"true"` | Value of `delete_column` that means deleted |
| `source.where` | none | Eventhouse only: a KQL predicate over the columns, such as `CreatedAt > ago(730d)`. Comparisons, string operators, `and`/`or`/`not` and common scalar functions are accepted; anything else is refused. |
| `target.eventhouse` | – | Eventhouse query URI |
| `target.database` | – | KQL database |
| `target.index_name` | `<table>_search` | Custom index name: lowercase letters, digits and `_` |
| `target.index_suffix` | – | Second index on the same table: `summary` gives `<table>_summary_search` |
| `embedding.endpoint` | env `FVS_AOAI_ENDPOINT` | Azure OpenAI or Foundry endpoint (Entra ID auth, no keys) |
| `embedding.deployment` | `text-embedding-3-small` | Embedding deployment |
| `embedding.model` | same as deployment | Model name. Queries use the same model. |
| `embedding.dimensions` | `1536` | Vector size. text-embedding-3 models can be shortened, for example to 512. |
| `embedding.reuse_unchanged` | `true` | Keep each chunk's vector, keyed by a hash of the model settings and the exact text. Builds send only changed text to the model. |
| `chunking.enabled` | `true` | Split long text so each chunk gets its own vector. Results carry the key of their row. |
| `chunking.max_chars` | `2000` | Chunk size in characters |
| `chunking.overlap` | `200` | Overlap between chunks |
| `vector.metric` | `cosine` | `cosine` (vectors L2-normalised for semantic similarity), `euclidean` or `dotProduct` |
| `vector.build_effort` | `balanced` | `fast`, `balanced` or `accurate`: training effort |
| `vector.search_effort` | `balanced` | `fast`, `balanced` or `accurate`: clusters probed per query |
| `vector.k` | `50` | Nearest neighbours fetched before fusion and reranking |
| `search.mode` | `hybrid` | `hybrid` (keyword + vector, RRF), `vector` or `keyword` |
| `search.top` | `10` | Results returned |
| `search.semantic` | `true` | Rerank the top results (`@search.reranker_score`, 0 to 4) |
| `search.select` | all fields except vectors | Columns returned |
| `search.group_chunks` | `true` | With chunking: one result per source row, its best chunk. `false` returns every matching chunk. |
| `reranker.kind` | `feature` | `feature` (in-process, about 5 ms), `onnxCrossEncoder`, `azureOpenAIChat` or `webApi` |
| `reranker.window` | `50` | Results reranked |
| `reranker.cache_size` | `50000` | Reranker score cache entries (0 turns it off) |
| `reranker.model_path` | – | `onnxCrossEncoder`: `.onnx` file, for example in Lakehouse `Files/` |
| `reranker.tokenizer_path` | – | `onnxCrossEncoder`: `tokenizer.json` |
| `reranker.deployment` | – | `azureOpenAIChat`: chat deployment |
| `reranker.endpoint` | embedding endpoint | `azureOpenAIChat`: a different resource |
| `reranker.url` | – | `webApi`: scoring endpoint |
| `auth.mode` | `auto` | `auto` (notebook identity in Fabric, else DefaultAzureCredential), `notebook`, `managed_identity`, `service_principal` or `default` |
| `auth.client_id` | – | User-assigned managed identity or service principal |
| `auth.tenant_id` | – | Service principal tenant |
| `auth.client_secret_env` | – | **Name** of the environment variable that holds the secret. The secret itself is never put in options. |
| `auth.certificate_path` | – | Service principal certificate (preferred over a secret) |
| `types` | read from the table | Per-column type override, for example `{"published_at": "Edm.DateTimeOffset"}` |

The options become part of the index definition, except `auth`, which is never stored. After a change, call
`create_index_from_table` again, and then `build_index` when the change affects the documents.

## Aliases

An alias file gives short names to these settings:

```json
{
  "_defaults": {
    "eventhouse": "${FVS_EVENTHOUSE}",
    "database": "${FVS_DATABASE:-VectorsDB}",
    "options": {"embedding": {"endpoint": "${FVS_AOAI_ENDPOINT}"}}
  },
  "SupportArticles": {
    "table": "support_articles", "key": "article_id", "text": "body", "title": "headline",
    "filters": ["category", "product", "published_at"], "columns": ["url"]
  }
}
```

```python
from fabric_search import SearchClient
from fabric_search.indexes import SearchIndexClient

indexes = SearchIndexClient.from_alias("SupportArticles")
index = indexes.create_index_from_alias("SupportArticles")      # once, and after a change in the file
indexes.build_index(index.name)                                 # once, and on a schedule

SearchClient.from_alias("SupportArticles").search("reset my password")
```

- **Where the file is found:** `aliases_file=`, else the variable `FVS_ALIASES_FILE`, else `fvs_aliases.<FVS_ENV>.jsonc`
  or `.json`, then `fvs_aliases` or `search_tables` with either extension, in the working directory,
  `/lakehouse/default/Files` or `/lakehouse/default/Files/search`. Two candidates at the same level are an error.
- **Format:** comments and trailing commas are allowed. `${VAR}` and `${VAR:-default}` read environment variables.
- **Searching only:** an alias needs just the `table`, or `options.target.index_name`, to find an index that exists.
- **Secrets** do not belong in the file. `auth.client_secret_env` holds the *name* of a variable.

[samples/aliases](../../samples/aliases) has a worked example and templates with every setting.

## Environment variables

Precedence, lowest first: defaults, `FVS_*` variables, `_defaults` of the alias file, the alias, `FVS_<ALIAS>_*`
variables, arguments in code. `FVS_EVENTHOUSE`, `FVS_DATABASE`, `FVS_WORKSPACE` and `FVS_LAKEHOUSE` also beat the alias
file, so a file that names a development Eventhouse cannot win in production.

| Group | Variables |
|---|---|
| Files | `FVS_ENV`, `FVS_ALIASES_FILE`, `FVS_ENV_FILE` (a `.env` file read on first use) |
| Location | `FVS_EVENTHOUSE`, `FVS_DATABASE`, `FVS_INDEX_SUFFIX`, `FVS_WORKSPACE`, `FVS_LAKEHOUSE` |
| Embedding | `FVS_AOAI_ENDPOINT`, `FVS_EMBEDDING_DEPLOYMENT`, `FVS_EMBEDDING_MODEL`, `FVS_EMBEDDING_DIMENSIONS` |
| Vector index | `FVS_BUILD_EFFORT`, `FVS_SEARCH_EFFORT` |
| Reranker | `FVS_RERANKER_KIND`, `_DEPLOYMENT`, `_ENDPOINT`, `_MODEL_PATH`, `_TOKENIZER_PATH`, `_URL` |
| Identity | `FVS_AUTH_MODE`, `FVS_CLIENT_ID`, `FVS_TENANT_ID`, `FVS_CLIENT_SECRET_ENV`, `FVS_CERTIFICATE_PATH`; `AZURE_CLIENT_ID`, `AZURE_TENANT_ID` and `AZURE_CLIENT_CERTIFICATE_PATH` when those are not set |
| One alias | `FVS_<ALIAS>_TABLE`, `_KEY`, `_TEXT`, `_TITLE`, `_FILTERS`, `_COLUMNS`, `_SEARCHABLE`, `_EVENTHOUSE`, `_DATABASE`, `_INDEX_NAME`, `_INDEX_SUFFIX`, `_DELETE_COLUMN`, `_WHERE`, `_OPTIONS`; `SupportArticles` becomes `SUPPORT_ARTICLES` |

`SearchIndexClient.from_environment()` connects to `FVS_EVENTHOUSE` and `FVS_DATABASE`.
`fabric_search.check_environment(["SupportArticles"])` lists the variables that are set, what each one sets, and
misspelt ones.

`load_env_file(path)` accepts only `FVS_*` names, plus `AZURE_CLIENT_ID` and `AZURE_TENANT_ID` when you pass them in
`allow=`. Proxy, certificate and secret variables are refused, so a file in a shared folder cannot redirect traffic or
change the identity. Eventhouse hosts still have to be approved in code with `trust_kusto_hosts`.
