# -*- coding: utf-8 -*-
"""FastAPI 服务端包。"""
from .deps import AppContainer
from .server import app, create_app

__all__ = ["AppContainer", "app", "create_app"]
