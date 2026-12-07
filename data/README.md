# data/

Runtime directory, git-ignored except this file and `samples/`.

- `recordings/`  JSONL of every event published by the live producers (input for `replay`)
- `metrics/`     `indexing.jsonl` and `queries.jsonl` (see README, Metrics)
- `cache/`       embedding model files and NWS point to zone lookups
- `samples/`     small recordings kept in git so the pipeline can be demonstrated offline
