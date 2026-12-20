# FAQ & Troubleshooting

## Docker sandbox unavailable on Windows host shell?
- On Windows 11 + WSL2, ensure Docker Desktop **WSL Integration** is enabled for Ubuntu and run `PROVEIT_REQUIRE_DOCKER=1 pytest -m integration -v` inside your WSL2 Ubuntu terminal rather than restricted non-WSL shells.

## Seeing `Could not load model BAAI/bge-small-en-v1.5` offline?
- Either warm the ONNX model cache once with internet access or pass `--hash-embed` (`proveit index --hash-embed`, `proveit bench --repo . --hash-embed`) for deterministic zero-download keyword+hash vector indexing.

## `proveit bench --repo .` warns about shallow history (`1 commit`)?
- Shallow clones (`git clone --depth 1`) only have a single commit, so SZZ bug-fix blame cannot traverse parent commits. Run `git fetch --unshallow` (or use `fetch-depth: 0` in Actions) to enable SZZ mining alongside AST mutations.

## Hitting Gemini 429 rate limits?
- Set `rate_limit.rpm: 10` in `.proveit.yml`, keep semantic caching enabled (`cache.semantic.enabled: true`), or switch to local Ollama (`provider: ollama`, `local_only: true`).

## How do I disable a noisy review category permanently?
- Run `proveit learn aggregate ...` and merge the proposed `.proveit/learned.yml` Pull Request (`PROVEN` defects are still reported so verified regressions are never hidden silently).
