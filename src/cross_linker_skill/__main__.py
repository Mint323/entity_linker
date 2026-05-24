#!/usr/bin/env python3
"""
CLI 入口：跨平台账号Link

用法:
    python -m cross_linker_skill torvalds --source Github --targets Linkedin X
    python -m cross_linker_skill --json torvalds --source Github --targets Linkedin X
"""

import argparse
import asyncio
import json

from .main import link_accounts


async def _run(args):
    result = await link_accounts(
        username=args.username,
        source=args.source.lower(),
        targets=[t.lower() for t in args.targets],
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"Github:   {result.github}")
        print(f"LinkedIn: {result.linkedin}")
        print(f"X:        {result.x}")
        print(f"Reason:   {result.reason}")


def main():
    parser = argparse.ArgumentParser(description="跨平台账号Link工具")
    parser.add_argument("username", help="源平台用户名")
    parser.add_argument("--source", required=True, choices=["Linkedin", "X", "Github"], help="源平台")
    parser.add_argument("--targets", required=True, nargs="+", choices=["Linkedin", "X", "Github"], help="目标平台")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式输出结果")

    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
