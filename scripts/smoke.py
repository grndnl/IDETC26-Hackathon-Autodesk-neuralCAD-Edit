"""Smoke tests for Autodesk3 Harness.

Offline tests always run. Live provider tests run when credentials exist.

  PYTHONPATH=src python scripts/smoke.py
  PYTHONPATH=src python scripts/smoke.py --live-api
  PYTHONPATH=src python scripts/smoke.py --live-oauth
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def smoke_offline() -> None:
    from harness.config import load_settings
    from harness.context import ContextPolicy, build_handoff_messages
    from harness.session import SessionStore
    from harness.tools import build_builtin_tools

    settings = load_settings()
    store = SessionStore(settings.workspace, agent_id="smoke")
    root = store.create_session(label="smoke-root", agent_role="main")
    child = store.create_session(label="smoke-child", agent_role="researcher", parent_id=root)
    assert store.get_meta(child).depth == 1
    assert store.get_meta(child).root_id == root
    store.current_session_id = root
    store.save_turn("user", "ping")
    assert store.load_session(root)[-1]["content"] == "ping"

    policy = ContextPolicy()
    handoff = build_handoff_messages(
        [{"role": "user", "content": "ctx"}],
        task="task",
        policy=policy,
        mode="none",
    )
    assert handoff[0]["content"] == "task"

    tools = build_builtin_tools(settings, settings.workspace)
    listing = tools.call("list_directory", {"path": "."})
    assert "SOUL.md" in listing or "IDENTITY.md" in listing
    print("PASS offline")


def smoke_live_api() -> None:
    from harness.config import load_settings
    from harness.providers.openai_compat import OpenAICompatProvider

    settings = load_settings()
    if not settings.provider.openai_api_key:
        raise SystemExit("SKIP live-api: set OPENAI_API_KEY in .env")
    provider = OpenAICompatProvider(
        api_key=settings.provider.openai_api_key,
        model=settings.provider.model,
        base_url=settings.provider.openai_base_url,
    )
    turn = provider.chat(
        [{"role": "user", "content": "Reply with exactly: OK"}],
        tools=None,
    )
    text = (turn.content or "").strip()
    print("PASS live-api", repr(text[:80]))


def smoke_oauth_load() -> None:
    """Load local Codex auth without calling the network."""
    from harness.auth.token_store import load_chatgpt_tokens
    from harness.config import load_settings
    from harness.providers.chatgpt_oauth import _messages_to_input, _turn_from_response

    settings = load_settings()
    path = settings.provider.chatgpt_auth_path
    if path is None or not path.exists():
        raise SystemExit("SKIP oauth-load: ChatGPT auth file missing (codex login)")
    tokens = load_chatgpt_tokens(path)
    assert tokens.ok, "missing access_token"
    items = _messages_to_input([{"role": "user", "content": "hi"}])
    assert items and items[0]["role"] == "user"
    turn = _turn_from_response(
        {
            "output": [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "OK"}],
                }
            ]
        }
    )
    assert turn.content == "OK"
    print(
        "PASS oauth-load",
        f"access={bool(tokens.access_token)}",
        f"refresh={bool(tokens.refresh_token)}",
        f"account={bool(tokens.account_id)}",
    )


def smoke_live_oauth() -> None:
    from harness.config import load_settings
    from harness.providers.chatgpt_oauth import ChatGPTOAuthProvider

    settings = load_settings()
    path = settings.provider.chatgpt_auth_path
    if path is None or not path.exists():
        raise SystemExit("SKIP live-oauth: ChatGPT auth file missing (codex login)")
    provider = ChatGPTOAuthProvider(
        path,
        model=settings.provider.chatgpt_model,
        proxy=settings.provider.proxy or settings.proxy,
        auto_detect_proxy=settings.provider.auto_detect_proxy,
    )
    turn = provider.chat(
        [{"role": "user", "content": "Reply with exactly: OK"}],
        tools=None,
    )
    text = (turn.content or "").strip()
    print("PASS live-oauth", repr(text[:80]), "tools=", len(turn.tool_calls))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-api", action="store_true")
    parser.add_argument("--live-oauth", action="store_true")
    parser.add_argument("--oauth-load", action="store_true", default=True)
    parser.add_argument("--no-oauth-load", action="store_true")
    args = parser.parse_args()
    smoke_offline()
    if args.oauth_load and not args.no_oauth_load:
        try:
            smoke_oauth_load()
        except SystemExit as exc:
            print(exc)
    if args.live_api:
        smoke_live_api()
    if args.live_oauth:
        smoke_live_oauth()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
