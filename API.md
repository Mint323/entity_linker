# Entity Linker HTTP API

本文档说明 `entity_linker` 服务的正式 HTTP JSON API。

- MCP: `http://<host>:1300/mcp`
- HTTP API: `http://<host>:1300/api/v1`
- Swagger UI: `http://<host>:1300/api/docs`
- ReDoc: `http://<host>:1300/api/redoc`
- OpenAPI JSON: `http://<host>:1300/api/openapi.json`
- Health: `http://<host>:1300/health`
- Metrics: `http://<host>:1300/metrics`

HTTP API 使用 FastAPI 实现，原 MCP 服务由 FastMCP 提供并挂载在同一个 ASGI 应用中。

## 认证

如果 `.env` 中配置了 `SERVER_API_KEY`，除 `/health`、`/metrics`、demo 页面、`/api/docs`、`/api/redoc` 和 `/api/openapi.json` 外，请求都需要携带 Bearer Token：

```bash
Authorization: Bearer <SERVER_API_KEY>
```

如果 `SERVER_API_KEY` 为空，则不需要认证，适合开发环境。

## 通用约定

- 请求体：`Content-Type: application/json`
- 成功响应：

```json
{
  "ok": true,
  "data": {}
}
```

- 失败响应：

```json
{
  "ok": false,
  "error": "错误信息",
  "field": "可选，出错字段"
}
```

- 超时响应：HTTP `504`，受 `.env` 中 `TOOL_TIMEOUT` 控制，默认 `120` 秒。
- 服务端错误：HTTP `500`，可查看 `entity-linker.log` 或进程日志。

## API 索引

### `GET /api/v1`

返回当前 API 版本、是否需要认证、超时时间和接口列表。

```bash
curl http://127.0.0.1:1300/api/v1 \
  -H "Authorization: Bearer <SERVER_API_KEY>"
```

## 跨平台账号链接

### `POST /api/v1/link-accounts`

给定 GitHub / LinkedIn / X 中的一个账号，查找同一人在其它平台的账号。

请求字段：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `username` | string | 是 | 来源账号。`github` / `x` 传用户名，`linkedin` 传完整 LinkedIn URL |
| `source` | string | 是 | 来源平台：`github`、`linkedin`、`x` |
| `targets` | string[] 或 string | 是 | 目标平台，支持 `github`、`linkedin`、`x`，不能只包含来源平台 |

请求示例：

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

响应示例：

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

字段校验：

- GitHub 用户名：1-39 位字母、数字或连字符，不能以连字符开头或结尾。
- X 用户名：1-15 位字母、数字或下划线，可带 `@` 前缀。
- LinkedIn：必须是完整 URL，例如 `https://www.linkedin.com/in/john-doe`。

## GitHub Followers 数量

### `POST /api/v1/github/followers-count`

查询 GitHub 用户 followers 数量。

请求字段：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `github_username` | string | 是 | GitHub 用户名。也兼容字段名 `username` |

请求示例：

```bash
curl -X POST http://127.0.0.1:1300/api/v1/github/followers-count \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <SERVER_API_KEY>" \
  -d '{"github_username": "torvalds"}'
```

响应示例：

```json
{
  "ok": true,
  "data": {
    "status": "found",
    "followers": 200000,
    "github_info": {
      "login": "torvalds",
      "html_url": "https://github.com/torvalds"
    }
  }
}
```

## GitHub 仓库 Stargazers

### `POST /api/v1/github/repo-stargazers`

查询 GitHub 仓库的 star 用户列表。

请求字段：

| 字段 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `owner` | string | 是 | 仓库 owner，GitHub 用户名或组织名 |
| `repo` | string | 是 | 仓库名 |
| `max_pages` | integer | 否 | 最大翻页数。`0` 表示使用服务默认限制，每页约 100 个用户 |

请求示例：

```bash
curl -X POST http://127.0.0.1:1300/api/v1/github/repo-stargazers \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer <SERVER_API_KEY>" \
  -d '{
    "owner": "openai",
    "repo": "openai-python",
    "max_pages": 1
  }'
```

响应示例：

```json
{
  "ok": true,
  "data": {
    "status": "found",
    "total_stargazers": 100,
    "stargazers": [
      {
        "login": "octocat",
        "html_url": "https://github.com/octocat"
      }
    ]
  }
}
```

## 状态码

| HTTP 状态码 | 说明 |
| --- | --- |
| `200` | 请求成功 |
| `400` | JSON 格式错误或参数校验失败 |
| `401` | 缺少或错误的 Bearer Token |
| `504` | 工具执行超时 |
| `500` | 服务内部错误 |

## 和 MCP 接口的关系

HTTP API 复用原 MCP 工具背后的业务函数、校验逻辑、缓存、指标和超时配置。MCP tool 名称和参数保持不变：

- `link_accounts`
- `get_followers_count`
- `get_repo_stargazers`
