"""Public exports for the Optimize proxy package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from superlocalmemory.optimize.proxy.lifecycle import (
    CachedResponse,
    CacheHook,
    CompressHook,
    HookChain,
    ProviderResponse,
    ProxyRequest,
    ensure_proxy_running,
    proxy_port,
)

if TYPE_CHECKING:
    from superlocalmemory.optimize.proxy.server import ProxyApp, build_proxy_router

__all__ = [
    "ProxyApp",
    "build_proxy_router",
    "ProxyRequest",
    "CachedResponse",
    "ProviderResponse",
    "CacheHook",
    "CompressHook",
    "HookChain",
    "ensure_proxy_running",
    "proxy_port",
]

#: Loaded on first use: ``server`` brings in the web framework, and the hook types
#: above are imported by every ``slm mcp`` process, which serves no proxy.
_FROM_SERVER = frozenset({"ProxyApp", "build_proxy_router"})


def __getattr__(name: str) -> Any:
    if name in _FROM_SERVER:
        from superlocalmemory.optimize.proxy import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
