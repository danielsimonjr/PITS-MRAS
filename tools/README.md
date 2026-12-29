# tools/

Repository tooling. Each tool lives in its own folder with its own README.

| Tool | What it does |
|---|---|
| [`create-dependency-graph/`](create-dependency-graph/) | Python generator for the graph-backed docs under `docs/architecture/` (`DEPENDENCY_GRAPH.md`, `TEST_COVERAGE.md`, `unused-analysis.md`, the `.json`/`.yaml` reports). Run: `python tools/create-dependency-graph/create_dependency_graph.py --include-tests`. Full options: [`create-dependency-graph/README.md`](create-dependency-graph/README.md) |

No tools are invoked by CI directly; CI runs `pytest`, `ruff` and `mypy` (see
`.github/workflows/ci.yml`).

`tools/.gitignore` ignores Node build artifacts (`node_modules/`, `dist/`, `*.exe`,
`package-lock.json`) left over from two node-based tools (`chunking-for-files`,
`compress-for-context`) removed in commit `4dd069f`. It stays as a harmless guard; no
current tool produces those paths.
