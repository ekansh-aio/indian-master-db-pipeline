# schemas/

Elasticsearch index mapping definitions. One file per collection.

| File | Index | Shards | Notes |
|---|---|---|---|
| `hc.json` | `hc_judgements` | 8 | Nested chunks with 384-dim dense vector; rich court metadata (bench, court_code, CNR, etc.) |
| `sc.json` | `sc_judgements` | 8 | Identical structure to `hc.json` |

These are applied once at index creation via `ensure_index()` in `core/elasticsearch_client.py`.
To recreate an index from scratch, pass `--recreate-index` to the relevant pipeline's `--stage es`.
