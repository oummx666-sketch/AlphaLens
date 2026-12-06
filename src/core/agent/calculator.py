# -*- coding: utf-8 -*-
"""基于 Python AST 的领域无关安全数学计算器工具（严禁 eval，消除大模型算数幻觉）。"""
from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable, Dict

from src.core.agent.tools import ToolSpec

_BINARY_OPS: Dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: Dict[type, Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: Dict[str, Callable[..., Any]] = {
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
    "sqrt": math.sqrt,
}

MAX_EXPONENT = 100.0
MAX_EXPR_LENGTH = 300


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")
        return float(node.value)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return float(_UNARY_OPS[type(node.op)](_eval_node(node.operand)))

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"幂指数超出安全限制 (|{right}| > {MAX_EXPONENT})")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("除数不能为 0")
        return float(_BINARY_OPS[type(node.op)](left, right))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCS:
            raise ValueError("不允许调用未授权函数或属性方法")
        if node.keywords:
            raise ValueError("计算器函数不支持关键字参数")
        func = _SAFE_FUNCS[node.func.id]
        if node.func.id == "sum":
            if len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
                vals = [_eval_node(el) for el in node.args[0].elts]
                return float(sum(vals))
            vals = [_eval_node(a) for a in node.args]
            return float(sum(vals))
        args = [_eval_node(a) for a in node.args]
        if node.func.id == "pow":
            if len(args) != 2:
                raise ValueError("pow() 仅支持两个参数 (base, exp)")
            if abs(args[1]) > MAX_EXPONENT:
                raise ValueError(f"幂指数超出安全限制 (|{args[1]}| > {MAX_EXPONENT})")
            return float(operator.pow(args[0], args[1]))
        if node.func.id == "round" and len(args) == 2:
            return float(round(args[0], int(args[1])))
        return float(func(*args))

    if isinstance(node, (ast.List, ast.Tuple)):
        raise ValueError("列表/元组仅允许作为 sum() 参数使用")

    raise ValueError(f"不允许的语法节点: {type(node).__name__}")


def safe_calculate(expression: str) -> float:
    """安全计算纯数学表达式，拒绝一切变量、导入、属性访问及代码注入。"""
    expr = (expression or "").strip()
    if not expr:
        raise ValueError("表达式不能为空")
    if len(expr) > MAX_EXPR_LENGTH:
        raise ValueError(f"表达式长度超过上限 ({MAX_EXPR_LENGTH})")
    expr = expr.replace("（", "(").replace("）", ")").replace("，", ",")
    tree = ast.parse(expr, mode="eval")
    result = _eval_node(tree)
    if math.isnan(result) or math.isinf(result):
        raise ValueError("计算结果超出有限实数范围")
    return result


def build_calculator_tool(
    *,
    description: str | None = None,
    example_hint: str | None = None,
) -> ToolSpec:
    """构建通用 AST 安全计算器 ToolSpec，允许各领域插件定制描述与示例。"""

    async def _handler(args: Dict[str, Any]) -> Dict[str, Any]:
        expr = str(args.get("expression") or "").strip()
        precision = int(args.get("precision", 4))
        precision = max(0, min(precision, 8))
        val = safe_calculate(expr)
        return {
            "ok": True,
            "expression": expr,
            "result": round(val, precision),
            "raw_result": val,
        }

    desc = description or (
        "基于 AST 的安全精确数学计算器。凡涉及差值、增速、百分比提升、比例、倍数、平均值、加速比等数值运算，"
        "必须调用本工具计算，严禁模型心算。支持 + - * / ** % 以及 round/abs/min/max/sum/pow/sqrt。"
    )
    ex = example_hint or "纯数学表达式，例如 '(84.2 - 79.5) / 79.5 * 100' 或 '1688.38 - 1309.71'"

    return ToolSpec(
        name="python_calculator",
        description=desc,
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": ex,
                },
                "precision": {
                    "type": "integer",
                    "description": "保留小数位数，默认 4",
                    "default": 4,
                },
            },
            "required": ["expression"],
        },
        handler=_handler,
    )
