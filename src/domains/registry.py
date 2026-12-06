# -*- coding: utf-8 -*-
"""插件注册表：统一发现与装配所有领域插件，底座与 API 层零硬编码。"""
from __future__ import annotations

from typing import Callable, Dict, List

from src.core.domain import DomainPlugin, GeneralPlugin
from src.domains.finance import FinancePlugin
from src.domains.papers import PapersPlugin

PluginFactory = Callable[[], DomainPlugin]

_PLUGIN_FACTORIES: Dict[str, PluginFactory] = {
    "general": GeneralPlugin,
    "finance": FinancePlugin,
    "papers": PapersPlugin,
}


def register_plugin(name: str, factory: PluginFactory) -> None:
    """动态注册新的垂直领域插件（供扩展领域或单测注入使用）。"""
    key = (name or "").strip().lower()
    if not key:
        raise ValueError("插件名称不能为空")
    _PLUGIN_FACTORIES[key] = factory


def list_plugin_names() -> List[str]:
    return list(_PLUGIN_FACTORIES.keys())


def create_plugin(name: str) -> DomainPlugin:
    key = (name or "").strip().lower()
    factory = _PLUGIN_FACTORIES.get(key)
    if factory is None:
        raise ValueError(f"未知领域插件: {name}，可用插件: {list_plugin_names()}")
    return factory()


def create_default_plugins() -> Dict[str, DomainPlugin]:
    return {name: factory() for name, factory in _PLUGIN_FACTORIES.items()}
