---
description: Inspect SuperLocalMemory L2 cache hits, configure 3h/6h/9h cache keep-alive, or invalidate stale cache entries across any IDE.
argument-hint: [status | keepalive 3h|6h|9h|off | semantic on|off | invalidate <tag> | clear]
---

Manage SuperLocalMemory's cross-IDE L2 cache and work-session keep-alive window:

> $ARGUMENTS

Follow the **slm-cache** skill and delegate complex context-budget tuning to **slm-optimize-advisor**.

Actions:

1. **Default / `status`**: Call `slm_optimize_stats` (or `slm cache status --json` when MCP is unavailable) and report L2 KV hits (exact + semantic), stale file auto-evictions, estimated tokens saved, and active keep-alive window remaining.
2. **`keepalive 3h | 6h | 9h | off`**: Run `slm cache keepalive <window> --json` to extend active L2 cache TTLs across an unbroken work block (auto-expires cleanly when the window ends; add `--upstream-ping` only when routing Anthropic API traffic through `slm proxy`).
3. **`semantic on | off`**: Run `slm cache semantic <on|off> --json` to toggle scoped semantic L2 fallback for non-code keys (`search:`, `url:`, `query:`; never applied to `file:`/`code:` keys).
4. **`invalidate <tag>` / `clear`**: Run `slm cache invalidate --tag <tag>` or `slm cache clear` to flush entries immediately.
