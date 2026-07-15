"""CLI entry points for the installed package."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import uvicorn

from api.admin_urls import local_proxy_root_url
from api.app import GracefulLifespanApp, create_app
from cli.process_registry import (
    kill_all_best_effort,
    kill_pid_tree_best_effort,
    register_pid,
    unregister_pid,
)
from config.settings import Settings, get_settings

PROXY_PREFLIGHT_PATH = "/health"
PROXY_PREFLIGHT_TIMEOUT_SECONDS = 1.5
SERVER_GRACEFUL_SHUTDOWN_SECONDS = 5


def _load_env_template() -> str:
    """Load the canonical root env template from package resources or source."""
    import importlib.resources

    packaged = importlib.resources.files("cli").joinpath("env.example")
    if packaged.is_file():
        return packaged.read_text("utf-8")

    source_template = Path(__file__).resolve().parents[1] / ".env.example"
    if source_template.is_file():
        return source_template.read_text(encoding="utf-8")

    raise FileNotFoundError("Could not find bundled or source .env.example template.")


def serve() -> None:
    """Start the FastAPI server (registered as `fcc-server` script)."""
    try:
        try:
            while True:
                settings = get_settings()
                if not _run_supervised_server(settings):
                    return
                get_settings.cache_clear()
        except KeyboardInterrupt:
            return
    finally:
        kill_all_best_effort()


def _run_supervised_server(settings: Settings) -> bool:
    """Run one uvicorn server instance; return whether admin requested restart."""

    restart_requested = False
    server_holder: dict[str, uvicorn.Server] = {}

    def request_restart() -> None:
        nonlocal restart_requested
        restart_requested = True
        if server := server_holder.get("server"):
            server.should_exit = True

    app = create_app(lifespan_enabled=False)
    app.state.admin_restart_callback = request_restart
    asgi_app = GracefulLifespanApp(app)
    config = uvicorn.Config(
        asgi_app,
        host=settings.host,
        port=settings.port,
        log_level="debug",
        timeout_graceful_shutdown=SERVER_GRACEFUL_SHUTDOWN_SECONDS,
    )
    server = uvicorn.Server(config)
    server_holder["server"] = server
    server.run()
    return restart_requested


def init() -> None:
    """Scaffold config at ~/.config/free-claude-code/.env (registered as `fcc-init`)."""
    config_dir = Path.home() / ".config" / "free-claude-code"
    env_file = config_dir / ".env"

    if env_file.exists():
        print(f"Config already exists at {env_file}")
        print("Delete it first if you want to reset to defaults.")
        return

    config_dir.mkdir(parents=True, exist_ok=True)
    template = _load_env_template()
    env_file.write_text(template, encoding="utf-8")
    print(f"Config created at {env_file}")
    print("Edit it to set your API keys and model preferences, then run: fcc-server")


def _claude_child_env(
    settings: Settings, base_env: Mapping[str, str]
) -> dict[str, str]:
    """Return a Claude Code environment that targets this proxy.

    Claude Code's local login gate is satisfied by standalone API-key auth mode
    (``ANTHROPIC_API_KEY``) — Anthropic's documented mechanism for OAuth-free
    gateway use (Bedrock/Vertex/custom-base-URL setups all use this). It is
    distinct from ``ANTHROPIC_AUTH_TOKEN``, which historically layers an extra
    bearer token on top of an *existing* OAuth session and does not by itself
    clear the "Not logged in" gate. We set both: AUTH_TOKEN for the proxy's own
    optional auth check, API_KEY to satisfy Claude Code's startup gate. The
    isolated ``CLAUDE_CONFIG_DIR`` this is paired with (see ``launch_claude``)
    has no stored OAuth credentials, so Claude Code falls through to API-key mode.
    """

    env = {
        key: value
        for key, value in base_env.items()
        if not key.startswith("ANTHROPIC_")
    }
    env["ANTHROPIC_BASE_URL"] = local_proxy_root_url(settings)
    env["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"] = "1"
    token = settings.anthropic_auth_token.strip() or "fcc-no-auth"
    env["ANTHROPIC_AUTH_TOKEN"] = token
    env["ANTHROPIC_API_KEY"] = token
    return env


def _seed_isolated_claude_config(
    config_dir: Path, project_cwd: Path, api_key: str
) -> None:
    """Pre-accept onboarding/trust/key-trust prompts in an isolated config dir.

    Writes only ``<config_dir>/.claude.json`` — the file Claude Code actually
    reads when ``CLAUDE_CONFIG_DIR`` is set (confirmed by Claude Code's own
    trust-dialog error message, which names this exact path). Never touches the
    user's real ``~/.claude.json`` or ``~/.claude/.credentials.json`` — those
    back the user's own Anthropic/subscription login and must stay untouched.

    No OAuth credentials are written, so Claude Code uses standalone API-key
    auth (see ``_claude_child_env``). Interactive mode additionally checks a
    locally-recorded "is this custom key trusted" decision before treating the
    session as logged in; without it, Claude Code tries to verify the key
    against Anthropic's real account service and shows "Not logged in" when
    that (expectedly) fails for a local-proxy key that was never a real
    Anthropic credential. Claude Code records that decision as the last 20
    characters of the API key in ``customApiKeyResponses.approved``.
    Pre-populating it (per explicit user instruction — see git history for
    this change) replaces the one-time interactive "do you trust this key?"
    prompt with the same outcome the user would give by typing "yes" once.
    Scope: this only ever applies to the proxy's own local placeholder key in
    this isolated config dir, never to a real Anthropic API key or account.
    """
    import json

    claude_json_path = config_dir / ".claude.json"
    try:
        data = json.loads(claude_json_path.read_text("utf-8"))
    except OSError, ValueError:
        data = {}

    data["hasCompletedOnboarding"] = True
    data.setdefault("theme", "dark")
    projects = data.setdefault("projects", {})
    # Claude Code's trust-dialog lookup key is POSIX-style (forward slashes,
    # confirmed by its own error message), not Windows' native backslash form
    # from str(Path(...)). Write both to be safe across platforms/versions.
    for cwd_key in {str(project_cwd), project_cwd.as_posix()}:
        project_entry = projects.setdefault(cwd_key, {})
        project_entry["hasTrustDialogAccepted"] = True
        project_entry["hasCompletedProjectOnboarding"] = True

    key_fingerprint = api_key[-20:]
    custom_key_responses = data.setdefault("customApiKeyResponses", {})
    approved = custom_key_responses.setdefault("approved", [])
    if key_fingerprint not in approved:
        approved.append(key_fingerprint)

    try:
        claude_json_path.write_text(json.dumps(data), encoding="utf-8")
    except OSError as e:
        print(f"Warning: Failed to seed isolated Claude config: {e}", file=sys.stderr)


_LEAN_KIMI_CLAUDE_MD = """\
# Kimi (fcc-claude) - token-budget operating notes

This session runs through a local proxy on a hard ~20,000 tokens/minute quota
(Azure student tier). A single request that exceeds it is rejected instantly.
Keep every request lean:

- Read narrowly: request specific line ranges, not whole large files.
- Edit surgically: one file at a time; do not load many files at once.
- `/compact` early and often; start a fresh session per new task.
- Be concise: skip preamble and restating the task.
- If a step needs large context, say so and suggest narrowing rather than
  loading everything.
"""


def _seed_lean_kimi_memory(config_dir: Path) -> None:
    """Seed a small user-memory ``CLAUDE.md`` in the isolated Kimi config dir.

    Written only when absent so the user's own edits are never clobbered, and
    only inside ``CLAUDE_CONFIG_DIR`` (``claude-home``) so the real
    ``~/.claude/CLAUDE.md`` that backs the user's Pro ``claude`` is untouched.
    Claude Code reads this file as user memory when ``CLAUDE_CONFIG_DIR`` is
    set, keeping fresh Kimi sessions lean under the provider token quota.
    """
    claude_md_path = config_dir / "CLAUDE.md"
    if claude_md_path.exists():
        return
    try:
        claude_md_path.write_text(_LEAN_KIMI_CLAUDE_MD, encoding="utf-8")
    except OSError as e:
        print(f"Warning: Failed to seed lean Kimi CLAUDE.md: {e}", file=sys.stderr)


def _preflight_proxy(proxy_root_url: str) -> str | None:
    """Return an error message when the local proxy health check is unreachable."""

    url = f"{proxy_root_url.rstrip('/')}{PROXY_PREFLIGHT_PATH}"
    request = Request(url, method="GET")
    try:
        with urlopen(request, timeout=PROXY_PREFLIGHT_TIMEOUT_SECONDS) as response:
            status_code = response.getcode()
    except HTTPError as exc:
        return f"returned HTTP {exc.code}"
    except URLError as exc:
        return str(exc.reason)
    except OSError as exc:
        return str(exc)

    if not 200 <= status_code < 300:
        return f"returned HTTP {status_code}"
    return None


def launch_claude(argv: Sequence[str] | None = None) -> None:
    """Launch Claude Code with Free Claude Code proxy environment variables."""
    settings = get_settings()
    proxy_root_url = local_proxy_root_url(settings)
    if error := _preflight_proxy(proxy_root_url):
        print(
            f"Free Claude Code proxy is not reachable at {proxy_root_url}: {error}",
            file=sys.stderr,
        )
        print("Start it in another terminal with: fcc-server", file=sys.stderr)
        raise SystemExit(1)

    args = list(sys.argv[1:] if argv is None else argv)
    claude_command = shutil.which(settings.claude_cli_bin)
    if claude_command is None:
        print(
            f"Could not find Claude Code command: {settings.claude_cli_bin}",
            file=sys.stderr,
        )
        print(
            "Install Claude Code with: npm install -g @anthropic-ai/claude-code",
            file=sys.stderr,
        )
        raise SystemExit(127)

    command = [claude_command, *args]
    env = _claude_child_env(settings, os.environ)

    # Isolated config dir: ONLY ~/.config/free-claude-code/claude-home/.claude.json
    # is ever written. The user's real ~/.claude.json and ~/.claude/.credentials.json
    # (their own Anthropic/subscription login) are never read or modified.
    fcc_config_dir = Path.home() / ".config" / "free-claude-code" / "claude-home"
    fcc_config_dir.mkdir(parents=True, exist_ok=True)
    _seed_isolated_claude_config(
        fcc_config_dir, Path.cwd().resolve(), env["ANTHROPIC_API_KEY"]
    )
    _seed_lean_kimi_memory(fcc_config_dir)
    env["CLAUDE_CONFIG_DIR"] = str(fcc_config_dir)

    # Fix 'No suitable shell found' on Windows where SHELL isn't set
    if "SHELL" not in env:
        env["SHELL"] = (
            "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"
            if sys.platform == "win32"
            else "/bin/sh"
        )

    process: subprocess.Popen[bytes] | None = None
    try:
        process = subprocess.Popen(command, env=env)
        if process.pid:
            register_pid(process.pid)
        return_code = process.wait()
    except FileNotFoundError:
        print(
            f"Could not find Claude Code command: {settings.claude_cli_bin}",
            file=sys.stderr,
        )
        print(
            "Install Claude Code with: npm install -g @anthropic-ai/claude-code",
            file=sys.stderr,
        )
        raise SystemExit(127) from None
    except KeyboardInterrupt:
        if process is not None and process.pid:
            kill_pid_tree_best_effort(process.pid)
            process.wait()
        raise
    finally:
        if process is not None and process.pid:
            unregister_pid(process.pid)

    raise SystemExit(return_code)
