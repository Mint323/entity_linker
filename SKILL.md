---
name: cross-linker-skill
description: >-
  Cross-platform account linking and GitHub intelligence. Finds a person's
  accounts across GitHub, LinkedIn, and X given one known account; queries
  GitHub follower counts and repository stargazer lists. Use when the user
  asks to find someone on another platform, look up GitHub followers, or
  retrieve who starred a repository.
---

# Cross Linker Skill

跨平台社交账号链接 MCP 工具集。

## 工具一览

### 1. `link_accounts` — 跨平台账号链接

给定一人在某平台的账号，找到其在其他平台的对应账号。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| username | string | 是 | GitHub/X 填用户名；LinkedIn 填完整 URL |
| source | string | 是 | `"github"` / `"linkedin"` / `"x"` |
| targets | string[] | 是 | 目标平台列表，如 `["linkedin", "x"]` |

**示例映射：**

| 用户意图 | tool 参数 |
|----------|-----------|
| 查 torvalds 的 LinkedIn 和 X | `{"username": "torvalds", "source": "github", "targets": ["linkedin", "x"]}` |
| 从 X 用户 elonmusk 找 GitHub | `{"username": "elonmusk", "source": "x", "targets": ["github"]}` |
| 从 LinkedIn 找 GitHub | `{"username": "https://www.linkedin.com/in/linus-torvalds", "source": "linkedin", "targets": ["github"]}` |

**返回示例：**
```json
{
  "github": "https://github.com/torvalds",
  "linkedin": "https://www.linkedin.com/in/linustorvalds",
  "x": "https://x.com/torvalds",
  "reason": {"github2linkedin": "...", "github2x": "..."}
}
```

### 2. `get_followers_count` — GitHub followers 数量

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| github_username | string | 是 | GitHub 用户名 |

**返回示例：**
```json
{"status": "found", "followers": 215, "github_info": {"login": "xxx", "name": "..."}}
```

### 3. `get_repo_stargazers` — 仓库 star 用户列表

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| owner | string | 是 | 仓库所有者 |
| repo | string | 是 | 仓库名 |
| max_pages | int | 否 | 最大翻页数（每页 100 人）。默认使用服务端上限（约 50 页 = 5000 人） |

**返回示例：**
```json
{"status": "found", "owner": "tkersey", "repo": "dotfiles", "total_stargazers": 46, "stargazers": [...]}
```

## 使用约束

- **平台名全小写**：`github`、`linkedin`、`x`
- **LinkedIn 作为 source 时**，`username` 必须传完整 URL（如 `https://www.linkedin.com/in/john-doe`）
- `link_accounts` 涉及多轮外部 API + LLM 分析，**耗时 10–60 秒**属正常
- 大仓库建议给 `get_repo_stargazers` 传 `max_pages` 限制范围

## 错误处理

返回 `status` 字段指示结果：

| status 值 | 含义 | 建议 |
|-----------|------|------|
| `"found"` | 成功找到 | 正常展示结果 |
| `"not_found"` | 搜索完成但未匹配 | 告知用户未找到，可建议换个平台或检查用户名 |
| `"user_not_exist"` / `"repo_not_exist"` | 源账号不存在 | 提示用户检查拼写 |
| `"api_error"` | 外部 API 故障 | 告知用户稍后重试 |

如果 tool 调用本身超时（服务端默认 120 秒上限），告知用户"查询耗时过长，请稍后重试"。
