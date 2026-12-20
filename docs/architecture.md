# ProveIt Architecture

ProveIt combines **Ask** (evidence-backed codebase Q&A) and **Review** (differential proof-backed PR review) on a single shared core engine.

## 1. Shared Engine Overview

```mermaid
flowchart TB
    subgraph Surfaces["User Surfaces"]
        CLI["CLI (proveit ask / review / bench)"]
        Action["GitHub Action (action.yml)"]
        VSCode["VS Code Extension (sidebar + diagnostics)"]
        App["GitHub App Server (FastAPI + Worker)"]
    end

    subgraph Engine["ProveIt Shared Core Engine"]
        Git["Git Layer (diffs, worktrees, blame, SZZ)"]
        Graph["Code Graph (tree-sitter AST, symbols, callers)"]
        Index["Hybrid Index (SQLite FTS5 + sqlite-vec + fastembed)"]
        Retrieval["Retrieval (RRF fusion, cross-encoder rerank, graph expansion)"]
        LLM["LLM Layer (OpenAI-compat Gemini/Ollama, Anthropic, caches, budgets)"]
        Security["Security Layer (secret redaction, injection delimiters)"]
        Sandbox["Hardened Docker Sandbox (network none, read-only, JUnit XML)"]
    end

    subgraph Capabilities["Capabilities"]
        Ask["Ask Agent (N1-N3: verified citations, exec checks, abstention)"]
        Review["Review & Proof Engine (N4-N6: diff proofs, static, blast radius)"]
    end

    CLI --> Ask
    CLI --> Review
    Action --> Ask
    Action --> Review
    VSCode -->|"127.0.0.1 + session token"| Ask
    VSCode -->|"127.0.0.1 + session token"| Review
    App --> Ask
    App --> Review

    Ask --> Retrieval
    Ask --> LLM
    Ask --> Sandbox
    Review --> Git
    Review --> Retrieval
    Review --> LLM
    Review --> Sandbox

    Retrieval --> Index
    Retrieval --> Graph
    Index --> Graph
    LLM --> Security
    Sandbox --> Git
```

## 2. Ask Flow (N1–N3)

```mermaid
flowchart LR
    Q["User Question + Commit SHA"] --> Cache{"Semantic Cache Hit?"}
    Cache -->|"Same SHA + retrieval hash match"| Out["Verified Answer"]
    Cache -->|"Miss"| Loop["Explicit Tool Agent Loop (max 8 steps)"]
    Loop -->|"search_code / read_file / find_symbol / git_blame"| Retrieval["Hybrid + Graph Retrieval"]
    Loop -->|"run_python (optional behavioral check)"| Sandbox["Docker Sandbox (--network none)"]
    Loop --> Draft["Structured Claims + Citations"]
    Draft --> DetVerify["Deterministic Verifier (file, lines, quote, symbol at SHA)"]
    DetVerify --> Entail["Lightweight Entailment Check"]
    Entail --> Gate{"Enough Verified Evidence?"}
    Gate -->|"Yes"| Out
    Gate -->|"No"| Abstain["Calibrated Abstention + What Was Searched"]
```

## 3. Review & Differential Proof Flow (N4–N6)

```mermaid
flowchart LR
    PR["Base + Head Commits"] --> Diff["Git Diff + Line Mapping + Filters"]
    Diff --> Blast["Code Graph Blast Radius (callers, tests)"]
    Diff --> Static["Static Tools (ruff, mypy mapped to diff lines)"]
    Diff --> Ctx["Hybrid Retrieval Context"]
    Ctx --> Cand["Candidate Findings (structured output)"]
    Cand --> Guard["Hallucination Guard (drop missing files/lines/snippets)"]
    Guard --> Proof["Differential Proof Engine (minimal pytest)"]
    Proof --> Head["Run on Head (Docker Sandbox)"]
    Head -->|"Fails as claimed"| Base["Run on Base (Docker Sandbox)"]
    Head -->|"Broken test"| Repair["Repair Loop (max 2 retries)"]
    Base -->|"Passes on Base (3x flake check)"| Proven["PROVEN REGRESSION"]
    Base -->|"New code / contract fail (3x)"| Defect["PROVEN DEFECT"]
    Static --> Confirmed["CONFIRMED"]
    Proven --> Render["Render (Markdown / JSON / SARIF 2.1.0)"]
    Defect --> Render
    Confirmed --> Render
```

## 4. Deployment Modes

```mermaid
flowchart LR
    Core["proveit Core Library"] --> M1["Local CLI (SQLite + Docker)"]
    Core --> M2["GitHub Action (Docker container, in-place PR comments)"]
    Core --> M3["VS Code Extension (local proveit serve over 127.0.0.1)"]
    Core --> M4["Self-Hosted App (FastAPI + PostgreSQL SKIP LOCKED + pgvector)"]
```
