# -*- coding: utf-8 -*-
"""``python -m src.mcp`` stdio 传输入口。"""
from __future__ import annotations

import asyncio

from .server import run_stdio_server


def main() -> None:
    try:
        asyncio.run(run_stdio_server())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
