# -*- coding: utf-8 -*-
"""Embedding 抽象接口与双模式实现（API / Local GPU）。"""
from .api import APIEmbedder
from .base import BaseEmbedder
from .factory import create_embedder
from .local import LocalBGEEmbedder

__all__ = ["BaseEmbedder", "APIEmbedder", "LocalBGEEmbedder", "create_embedder"]
