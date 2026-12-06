# -*- coding: utf-8 -*-
"""金融插件 AST 安全计算器（复用通用底座 src.core.agent.calculator，保持向后兼容导出）。"""
from __future__ import annotations

from src.core.agent.calculator import (
    MAX_EXPONENT,
    MAX_EXPR_LENGTH,
    build_calculator_tool as _build_core_calculator_tool,
    safe_calculate,
)
from src.core.agent.tools import ToolSpec


def build_calculator_tool() -> ToolSpec:
    return _build_core_calculator_tool(
        description=(
            "基于 AST 的安全精确数学计算器。凡涉及同比增速、净利率、占比、差值、倍数、复合增速等数值运算，"
            "必须调用本工具计算，严禁模型心算。支持 + - * / ** % 以及 round/abs/min/max/sum/pow/sqrt。"
        ),
        example_hint="纯数学表达式，例如 '(-239.44 / 1049.99) * 100' 或 '1688.38 - 1309.71'",
    )


__all__ = [
    "MAX_EXPONENT",
    "MAX_EXPR_LENGTH",
    "build_calculator_tool",
    "safe_calculate",
]
