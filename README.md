# Evidence Research Agent

An evidence-centric deep-research agent built with the OpenAI Agents SDK. It turns web sources into persisted evidence, produces cited reports, and preserves the provenance needed to inspect individual claims later.

## Quick Start

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), and Docker.

```powershell
Copy-Item .env.example .env
# Set DEEPSEEK_API_KEY and TAVILY_API_KEY in .env

docker compose up -d
uv sync --python 3.12
uv run evidence-research chat
```

Inside the interactive CLI, enter a research request directly or use:

- `/resume` — select a persisted conversation and continue it
- `/audit <question>` — inspect relevant claims, evidence passages, and sources
- `/new` — start a new conversation
- `/context` — inspect the current session memory
- `/show` — display the latest result again
- `/quit` — exit the CLI

Export the latest report:

```powershell
uv run evidence-research export-report <conversation-id> --format md
```

Available formats: `md`, `docx`, and `pdf`.

Agents SDK tracing is optional. To enable it, set `OPENAI_API_KEY` and `OPENAI_TRACING_ENABLED=true` in `.env`.

## Architecture

```mermaid
flowchart TB
    subgraph I[Conversation Interface]
        direction LR
        CLI[Interactive CLI] --> CMD{Command Dispatcher}

        subgraph C[Active Conversation]
            direction LR
            ACTIVE[Conversation ID<br/>and Memory]
            ACTIVE -->|User message| ROUTER[Semantic<br/>Message Router]
            ACTIVE -->|/audit question| AUDIT[Conversation-Scoped<br/>Audit]
        end

        CMD -->|/resume| RESUME[Session Recovery]
        RESUME --> ACTIVE
        CMD -->|/new or first message| ACTIVE
        CMD -->|export-report| EXPORT[Report Export]
    end

    subgraph H[Durable Run Harness]
        direction LR
        QUEUE[Persistent<br/>Run Queue] --> LEASE[Worker Lease<br/>and Heartbeat]
        LEASE --> RUNNER[Checkpointed<br/>Stage Runner]
        POLICY[Budgets · Timeouts<br/>Retries · Cancellation] --- RUNNER
    end

    subgraph R[Research and Evidence]
        direction LR
        MODE{Resolved Mode}
        MODE -->|Research| PLAN[Research Planning]
        MODE -->|Answer| ANSWER[Contextual<br/>Evidence Answer]
        MODE -->|Rewrite| REWRITE[Versioned<br/>Report Edit]
        PLAN --> SEARCH[Tavily Discovery]
        SEARCH --> FETCH[Fetch and Extract]
        FETCH --> SNAPSHOT[Immutable<br/>Source Snapshot]
        SNAPSHOT --> CHUNK[Hierarchical<br/>Chunking]
        CHUNK --> RETRIEVE[Hybrid Retrieval]
        RETRIEVE --> COVERAGE{Evidence Coverage}
        COVERAGE -->|Insufficient| SEARCH
    end

    subgraph W[Evidence-Grounded Writing]
        direction LR
        OUTLINE[Argument Blueprint<br/>and Evidence Outline] --> STRATEGY{Writing Strategy}
        STRATEGY -->|Serial| DRAFT[Single-Pass Writer]
        STRATEGY -->|Parallel| SECTIONS[Evidence-Mapped<br/>Section Writers]
        SECTIONS --> EDIT[Bounded Global<br/>Coherence Edit]
        DRAFT --> CITE[Citation Integrity<br/>Validation]
        EDIT --> CITE
        CITE -->|Repair| CREPAIR[Bounded Citation<br/>Repair]
        CREPAIR --> CITE
        CITE -->|Retry limit| PERSIST
        CITE -->|Pass| SCREEN[Risk-Based Claim<br/>Source Screening]
        SCREEN -->|Issue| GREPAIR[One-Pass Grounding<br/>Repair]
        SCREEN -->|Pass or skipped| PERSIST[Versioned Report<br/>and Audit Maps]
        GREPAIR --> PERSIST
    end

    subgraph P[PostgreSQL Evidence Store]
        direction LR
        SESSIONS[Conversations<br/>Memory Snapshots]
        RUNS[Runs · Checkpoints<br/>Events]
        SOURCES[Source Snapshots<br/>Chunks · Evidence]
        REPORTS[Reports · Spans<br/>Evidence Maps]
    end

    ROUTER --> QUEUE
    RUNNER --> MODE
    RUNNER <--> RUNS
    RESUME <--> SESSIONS
    ACTIVE <--> SESSIONS
    AUDIT <--> REPORTS
    AUDIT <--> SOURCES
    SNAPSHOT --> SOURCES
    COVERAGE -->|Sufficient| OUTLINE
    PERSIST --> REPORTS
    ANSWER <--> SESSIONS
    ANSWER <--> SOURCES
    REWRITE <--> REPORTS
    EXPORT --> REPORTS
    TRACE[Agents SDK<br/>Tracing] -. execution spans .-> R
    TRACE -. execution spans .-> W
```
