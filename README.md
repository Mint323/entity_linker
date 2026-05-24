<div align="center">
  <h1>Entity Linker</h1>
</div>

<p align="center">
  Cross-platform identity linking for GitHub, LinkedIn, and X.
  <br />
  Expose it as an MCP server, a FastAPI HTTP API, a CLI, or a Python package.
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a>
  ·
  <a href="#mcp-server">MCP Server</a>
  ·
  <a href="#http-api">HTTP API</a>
  ·
  <a href="API.md">API Reference</a>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-HTTP_API-009688?style=for-the-badge&logo=fastapi&logoColor=white">
  <img alt="MCP" src="https://img.shields.io/badge/MCP-Streamable_HTTP-111827?style=for-the-badge">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-ready-2496ED?style=for-the-badge&logo=docker&logoColor=white">
</p>

<br />

Entity Linker finds the same person across professional and social platforms.
Give it one public profile, and it follows direct evidence, search results,
profile metadata, and LLM-assisted verification to produce a normalized account map.

```text
Input
  source:  github
  user:    torvalds
  targets: linkedin, x

Output
  GitHub:   https://github.com/torvalds
  LinkedIn: https://www.linkedin.com/in/linus-torvalds
  X:        null
  Reason:   evidence-backed match or explicit not-found reasoning
```

## Why Entity Linker

| Capability | What it does |
| --- | --- |
| Cross-platform linking | Resolve GitHub, LinkedIn, and X accounts for the same person. |
| Evidence-first workflow | Prefer direct profile links, personal websites, READMEs, and public metadata before deeper inference. |
| LLM verification | Compare candidates with structured identity signals such as name, employer, location, education, links, and bio. |
| MCP native | Serve tools to Claude Desktop, Cursor, WorkBuddy, and other MCP clients over Streamable HTTP. |
| HTTP JSON API | Use the same engine from any app through FastAPI endpoints and OpenAPI docs. |
| Cache and observability | File cache, structured logs, health checks, metrics, timeouts, and optional Bearer auth. |

## Platform Matrix

| Source / Target | GitHub | LinkedIn | X |
| --- | --- | --- | --- |
| GitHub | - | Supported | Supported |
| LinkedIn | Supported | - | Supported |
| X | Supported | Supported | - |

Extra GitHub tools are included:

| Tool | Description |
| --- | --- |
| `get_followers_count` | Return a GitHub user's follower count. |
| `get_repo_stargazers` | Return users who starred a GitHub repository. |

## Quickstart

```bash
git clone https://github.com/Mint323/entity_linker.git
cd entity_linker

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and provide the required keys:

| Variable | Purpose |
| --- | --- |
| `SCRAPE_DO_TOKEN` | Proxy access for GitHub and LinkedIn crawling. |
| `X_API_BEARER_TOKEN` | X API v2 Bearer token. |
| `SERPERAPI_KEY` | Google search through Serper. |
| `CRAWL_API_URL` | Crawl service endpoint. |
| `CRAWL_API_TOKEN` | Crawl service token. |
| `OPENROUTER_API_KEY` | LLM calls through OpenRouter. |

Common optional settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SERVER_API_KEY` | empty | Set a Bearer token for production API/MCP access. |
| `LLM_MODEL` | `x-ai/grok-4.3` | Model used for candidate analysis and verification. |
| `REQUEST_TIMEOUT` | `30` | External request timeout in seconds. |
| `TOOL_TIMEOUT` | `120` | Per-tool execution timeout in seconds. |
| `MAX_STARGAZER_PAGES` | `50` | Maximum pages for stargazer collection. |
| `CACHE_DIR` | `/tmp/cross_linker_cache` | Persistent file cache directory. |

Start the service:

```bash
python server.py
```

Production-style launch:

```bash
uvicorn server:app \
  --host 0.0.0.0 \
  --port 1300 \
  --workers 1 \
  --timeout-keep-alive 300
```

Service URLs:

| URL | Purpose |
| --- | --- |
| `http://127.0.0.1:1300/mcp` | MCP Streamable HTTP endpoint. |
| `http://127.0.0.1:1300/api/v1` | HTTP API index. |
| `http://127.0.0.1:1300/api/docs` | Swagger UI. |
| `http://127.0.0.1:1300/api/redoc` | ReDoc. |
| `http://127.0.0.1:1300/health` | Health check. |
| `http://127.0.0.1:1300/metrics` | Runtime metrics. |

## MCP Server

Add Entity Linker to your MCP client:

```json
{
  "mcpServers": {
    "entity-linker": {
      "type": "streamableHttp",
      "url": "http://127.0.0.1:1300/mcp"
    }
  }
}
```

With production authentication:

```json
{
  "mcpServers": {
    "entity-linker": {
      "type": "streamableHttp",
      "url": "http://127.0.0.1:1300/mcp",
      "headers": {
        "Authorization": "Bearer <SERVER_API_KEY>"
      }
    }
  }
}
```

MCP tools:

| Tool | Parameters |
| --- | --- |
| `link_accounts` | `username`, `source`, `targets` |
| `get_followers_count` | `github_username` |
| `get_repo_stargazers` | `owner`, `repo`, `max_pages` |

## HTTP API

Find accounts across platforms:

```bash
curl -X POST http://127.0.0.1:1300/api/v1/link-accounts \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <SERVER_API_KEY>" \
  -d '{
    "username": "torvalds",
    "source": "github",
    "targets": ["linkedin", "x"]
  }'
```

Response shape:

```json
{
  "ok": true,
  "data": {
    "github": "https://github.com/torvalds",
    "linkedin": "https://www.linkedin.com/in/linus-torvalds",
    "x": null,
    "reason": {
      "github2linkedin": "matched via public profile evidence",
      "github2x": "no reliable match found"
    },
    "updated_at": "2026-05-18T08:00:00+00:00"
  }
}
```

More endpoints:

```bash
# Followers count
curl -X POST http://127.0.0.1:1300/api/v1/github/followers-count \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <SERVER_API_KEY>" \
  -d '{"github_username": "torvalds"}'

# Repository stargazers
curl -X POST http://127.0.0.1:1300/api/v1/github/repo-stargazers \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <SERVER_API_KEY>" \
  -d '{"owner": "openai", "repo": "openai-python", "max_pages": 1}'
```

See [API.md](API.md) for the full HTTP contract.

## CLI

```bash
# GitHub to LinkedIn
python run.py torvalds --source Github --targets Linkedin

# GitHub to LinkedIn and X
python run.py torvalds --source Github --targets Linkedin X

# LinkedIn to GitHub
python run.py "https://www.linkedin.com/in/linus-torvalds" \
  --source Linkedin \
  --targets Github

# X to LinkedIn and GitHub
python run.py elonmusk --source X --targets Linkedin Github

# JSON output
python run.py torvalds --source Github --targets Linkedin X --json
```

After installation, the package also exposes:

```bash
cross-linker torvalds --source Github --targets Linkedin X --json
```

## Python

```python
import asyncio
from cross_linker_skill import link_accounts


async def main():
    result = await link_accounts(
        "torvalds",
        source="github",
        targets=["linkedin", "x"],
    )
    print(result.to_public_dict())


asyncio.run(main())
```

## Docker

```bash
docker build -t entity-linker .

docker run -d \
  --name entity-linker \
  --env-file .env \
  -p 1300:1300 \
  entity-linker
```

## How Matching Works

Entity Linker uses a staged workflow. Fast and high-confidence evidence is tried first;
slower search and LLM verification are used only when needed.

```text
1. Validate the source account
2. Inspect direct social links and public profile fields
3. Crawl personal websites, blogs, and README links
4. Search for likely target-platform profiles
5. Build structured identity hints
6. Verify candidates with profile evidence
7. Cache found and confirmed-not-found results
```

This keeps common direct-link cases fast, while still supporting harder identity
matching cases where the same person uses different handles across platforms.

## Project Layout

```text
.
├── server.py                         # FastAPI + MCP server
├── run.py                            # CLI wrapper
├── API.md                            # HTTP API reference
├── Dockerfile
├── pyproject.toml
├── requirements.txt
├── src/cross_linker_skill/
│   ├── main.py                       # link_accounts entry point
│   ├── workflows.py                  # source-to-target orchestration
│   ├── settings.py                   # environment configuration
│   ├── cache.py                      # file cache
│   ├── metrics.py                    # runtime metrics
│   ├── github2linkedin/
│   ├── github2x/
│   ├── linkedin2github/
│   ├── linkedin2x/
│   ├── x2github/
│   ├── x2linkedin/
│   └── utils/                        # APIs, crawler, search, LLM analysis
├── tests/
└── static/demo.html
```

## Operations Notes

| Topic | Note |
| --- | --- |
| Secrets | Keep real credentials in `.env`; never commit them. Use `.env.example` as the template. |
| Auth | Set `SERVER_API_KEY` before exposing the service outside a trusted network. |
| Timeouts | Long identity searches can take tens of seconds. Tune `TOOL_TIMEOUT` for your client. |
| Cache | Default cache lives in `/tmp/cross_linker_cache`; remove it to force fresh lookups. |
| LinkedIn input | Use a full LinkedIn profile URL for LinkedIn source lookups. |

## Development

```bash
pip install -r requirements.txt
pytest
```

Before opening a pull request or publishing a release, verify that local artifacts
are ignored:

```bash
git status --short
```

## License

MIT
