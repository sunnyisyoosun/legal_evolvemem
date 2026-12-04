"""The API key, resolved in ONE place.

Three copies of this block existed (`legal_evolve`, `query_rewrite`,
`listwise_rerank`) and `learn_recipes` had none -- so a detached
`learn_recipes` run reached OpenRouter with no credential, got 401 eight
times, and recorded eight rows reading `rejected: invalid: no JSON object
in the response`. Anyone reading that store later would conclude the LLM
proposed eight recipes and measurement refused them all. The model never
answered.

This is the defect of 2026-12-02 in a different file: a run launched with
`setsid` inherits no exported variables, and an empty key reaches the
OpenAI client as "no credentials". That time it emptied four rewrite
caches. The lesson was written into three files and the fourth never got
it, which is the argument for one function.

The key is never printed, never passed in argv (world-readable in `ps` on
a shared machine), and never written into a run's config.
"""
from __future__ import annotations
import os
import sys

CONFIG_DIR = "/home/yoosun/evolve"


def api_key(explicit: str | None = None) -> str:
    """env, then `config.py`. Empty string when there is none."""
    if explicit and explicit != "EMPTY":
        return explicit
    for var in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        v = os.environ.get(var)
        if v:
            return v
    try:
        if CONFIG_DIR not in sys.path:
            sys.path.insert(0, CONFIG_DIR)
        import config as _C
        return str(getattr(_C, "CORE_LLM_API_KEY", "") or "")
    except Exception:                                        # noqa: BLE001
        return ""


def require(who: str, base_url: str = "", explicit: str | None = None) -> str:
    """The key, or exit. Checked BEFORE anything is written.

    A local endpoint needs no credential, so the check is skipped for
    localhost. Everything else refuses to start: a keyless run does not
    fail loudly, it writes a plausible-looking record of nothing.
    """
    k = api_key(explicit)
    if k:
        return k
    if any(h in (base_url or "") for h in ("localhost", "127.0.0.1", "0.0.0.0")):
        return "EMPTY"
    raise SystemExit(
        f"{who}: no API key. Checked OPENAI_API_KEY, OPENROUTER_API_KEY and "
        f"{CONFIG_DIR}/config.py (CORE_LLM_API_KEY). Refusing to start -- a "
        f"keyless run against {base_url or 'a remote endpoint'} records "
        f"rejections that the model never saw.")
