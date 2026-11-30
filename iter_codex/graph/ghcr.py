"""GitHub Container Registry (GHCR) and ORAS helper functions.

Provides:
- Git state introspection (commit, tag, remote, dirty)
- GHCR registry resolution and authentication
- Version tag computation with dev revision tracking
- ORAS push/pull prerequisites
- GitHub REST API client for package management
- Local graph manifest persistence
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import click

from iter_codex import __version__

# ============================================================================
# Constants
# ============================================================================

LOCAL_GRAPH_MANIFEST = Path.home() / ".config" / "iter-codex" / "graph-manifest.json"

GITHUB_API = "https://api.github.com"

SCOPE_FIX_HINT = (
    "\n  Your token lacks the required GitHub API scopes for package management."
    "\n  Fix: set GHCR_TOKEN to a PAT with read:packages + delete:packages scopes."
    "\n  Create one at: https://github.com/settings/tokens/new"
    "\n    Required scopes: read:packages, write:packages, delete:packages"
)


# ============================================================================
# Git helpers
# ============================================================================


def get_git_info() -> dict:
    """Get current git state: commit, tag, remote, dirty status."""
    info = {
        "commit": None,
        "commit_short": None,
        "tag": None,
        "is_dirty": False,
        "remote_owner": None,
        "remote_url": None,
        "is_fork": False,
    }

    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    )
    if result.returncode == 0:
        info["commit"] = result.stdout.strip()
        info["commit_short"] = info["commit"][:7]

    result = subprocess.run(
        ["git", "describe", "--tags", "--exact-match", "HEAD"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        info["tag"] = result.stdout.strip()

    result = subprocess.run(
        ["git", "status", "--porcelain", "-uno"],
        capture_output=True,
        text=True,
    )
    info["is_dirty"] = bool(result.stdout.strip())

    result = subprocess.run(
        ["git", "remote", "get-url", "origin"], capture_output=True, text=True
    )
    if result.returncode == 0:
        url = result.stdout.strip()
        info["remote_url"] = url
        if "github.com" in url:
            if url.startswith("git@"):
                parts = url.split(":")[-1].replace(".git", "").split("/")
            else:
                parts = url.replace(".git", "").split("/")
            if len(parts) >= 2:
                info["remote_owner"] = parts[-2]

        info["is_fork"] = (
            info["remote_owner"] is not None
            and info["remote_owner"].lower() != "iterorganization"
        )

    return info


# ============================================================================
# Registry helpers
# ============================================================================


def get_registry(git_info: dict, force_registry: str | None = None) -> str:
    """Determine GHCR registry based on git remote or explicit override."""
    if force_registry:
        return force_registry

    if git_info["is_fork"] and git_info["remote_owner"]:
        return f"ghcr.io/{git_info['remote_owner'].lower()}"
    return "ghcr.io/iterorganization"


def get_version_tag(
    git_info: dict,
    dev: bool = False,
    version_override: str | None = None,
) -> str:
    """Determine version tag for push.

    For dev pushes, auto-increments a revision counter per base version
    so that successive pushes from the same commit produce unique tags:
      0.5.0.dev123-abc1234-r1, 0.5.0.dev123-abc1234-r2, ...

    The revision counter is tracked in the local graph manifest and
    resets when the base version changes (new commit or version bump).
    """
    if dev:
        version = version_override or __version__
        base = version.replace("+", "-")
        revision = next_dev_revision(base)
        return f"{base}-r{revision}"
    if git_info["tag"]:
        return git_info["tag"]
    raise click.ClickException(
        "Not on a git tag. Use --dev for development push, or create a tag first."
    )


def next_dev_revision(base_version: str) -> int:
    """Get next revision number for a dev push.

    Reads the graph manifest to find the last pushed revision for this
    base version. Returns last_revision + 1, or 1 if no previous push.
    """
    manifest = get_local_graph_manifest()
    if manifest:
        last_base = manifest.get("dev_base_version")
        last_rev = manifest.get("dev_revision", 0)
        if last_base == base_version:
            return last_rev + 1
    return 1


def save_dev_revision(base_version: str, revision: int) -> None:
    """Save the current dev revision to the graph manifest."""
    manifest = get_local_graph_manifest() or {}
    manifest["dev_base_version"] = base_version
    manifest["dev_revision"] = revision
    save_local_graph_manifest(manifest)


def get_package_name(
    facilities: list[str] | None = None,
    *,
    without_dd: bool = False,
    dd_only: bool = False,
) -> str:
    """Get the GHCR package name, optionally scoped to facilities.

    Args:
        facilities: If given, appends sorted facility IDs to the name.
        without_dd: If True, appends ``-without-dd`` suffix.
        dd_only: If True, uses ``iter-codex-graph-dd`` (DD-only graph).

    Returns:
        Package name, e.g. ``"iter-codex-graph-iter-tcv-without-dd"``.
    """
    if dd_only:
        return "iter-codex-graph-dd"
    parts = ["iter-codex-graph"]
    if facilities:
        parts.extend(sorted(facilities))
    if without_dd:
        parts.append("without-dd")
    return "-".join(parts)


# ============================================================================
# Prerequisites
# ============================================================================


def require_clean_git(git_info: dict) -> None:
    if git_info["is_dirty"]:
        raise click.ClickException(
            "Working tree has uncommitted changes. Commit or stash first."
        )


def require_oras() -> None:
    if not shutil.which("oras"):
        raise click.ClickException(
            "oras not found in PATH. Install from: "
            "https://github.com/oras-project/oras/releases"
        )


def require_apptainer() -> None:
    if not shutil.which("apptainer"):
        raise click.ClickException("apptainer not found in PATH")


def require_gh() -> None:
    if not shutil.which("gh"):
        raise click.ClickException(
            "gh CLI not found. Install from: https://cli.github.com/"
        )


# ============================================================================
# GHCR authentication
# ============================================================================


def login_to_ghcr(token: str | None) -> None:
    if not token:
        return

    result = subprocess.run(
        ["oras", "login", "ghcr.io", "-u", "token", "--password-stdin"],
        input=token,
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise click.ClickException(f"GHCR login failed: {result.stderr}")


# ============================================================================
# Graph manifest persistence
# ============================================================================


def get_local_graph_manifest() -> dict | None:
    if LOCAL_GRAPH_MANIFEST.exists():
        return json.loads(LOCAL_GRAPH_MANIFEST.read_text())
    return None


def save_local_graph_manifest(manifest: dict) -> None:
    LOCAL_GRAPH_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest["loaded_at"] = datetime.now(UTC).isoformat()
    LOCAL_GRAPH_MANIFEST.write_text(json.dumps(manifest, indent=2))


# ============================================================================
# Version sync
# ============================================================================


def ensure_fresh_version() -> str:
    """Run ``uv sync`` to refresh the installed package version.

    hatch-vcs bakes the version at install time from the git state.
    Without a sync, __version__ can be stale (wrong commit hash and
    dev count).  Returns the refreshed version string.
    """
    click.echo("  Syncing package version (uv sync)...")
    result = subprocess.run(
        ["uv", "sync"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        raise click.ClickException(
            f"uv sync failed (version would be stale):\n{result.stderr}"
        )
    # Re-read the freshly computed version
    import importlib

    import iter_codex

    importlib.reload(iter_codex)
    return iter_codex.__version__


# ============================================================================
# Registry tag operations
# ============================================================================


def resolve_latest_tag(
    registry: str,
    token: str | None = None,
    pkg_name: str = "iter-codex-graph",
) -> str:
    """Resolve the most recent tag when 'latest' doesn't exist.

    Checks for 'latest' first. If not found, picks the most recent tag
    by sorting: release tags (semver) first, then dev tags by revision.
    """
    tags = list_registry_tags(registry, token, pkg_name)
    if not tags:
        raise click.ClickException(
            f"No graph versions found in {registry}/{pkg_name}.\n"
            "Push a graph first: iter-codex graph push --dev"
        )

    if "latest" in tags:
        return "latest"

    # Sort: prefer release tags (no 'dev'), then by revision number descending
    def _tag_sort_key(tag: str) -> tuple[int, int]:
        is_dev = 1 if ("dev" in tag or "-r" in tag) else 0
        rev = 0
        if "-r" in tag:
            try:
                rev = int(tag.rsplit("-r", 1)[-1])
            except ValueError:
                pass
        return (is_dev, -rev)

    tags.sort(key=_tag_sort_key)
    best = tags[0]
    click.echo(f"No 'latest' tag found. Using most recent: {best}")
    return best


def list_registry_tags(
    registry: str,
    token: str | None = None,
    pkg_name: str = "iter-codex-graph",
) -> list[str]:
    """List all tags in the GHCR registry."""
    login_to_ghcr(token)
    repo_ref = f"{registry}/{pkg_name}"
    result = subprocess.run(
        ["oras", "repo", "tags", repo_ref],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        if "not found" in result.stderr.lower():
            return []
        raise click.ClickException(f"Failed to list tags: {result.stderr}")
    return [t.strip() for t in result.stdout.strip().split("\n") if t.strip()]


def fetch_tag_messages(
    registry: str,
    tags: list[str],
    *,
    pkg_name: str = "iter-codex-graph",
) -> dict[str, str | None]:
    """Fetch the push message for each tag from OCI manifest annotations.

    Returns a mapping of tag -> message (None if no message was set).
    """
    messages: dict[str, str | None] = {}
    for tag in tags:
        ref = f"{registry}/{pkg_name}:{tag}"
        result = subprocess.run(
            ["oras", "manifest", "fetch", ref],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            messages[tag] = None
            continue
        try:
            manifest = json.loads(result.stdout)
            annotations = manifest.get("annotations", {})
            messages[tag] = annotations.get("org.opencontainers.image.description")
        except (json.JSONDecodeError, AttributeError):
            messages[tag] = None
    return messages


# ============================================================================
# CI dispatch
# ============================================================================


def dispatch_graph_quality(git_info: dict, version_tag: str, registry: str) -> None:
    """Fire a repository_dispatch event to trigger graph quality CI.

    Goes over the REST transport every other GitHub call in this repository
    uses. Silently skips when no token is configured or the dispatch fails.
    """
    owner = git_info.get("remote_owner", "iterorganization")
    repo = "iter-codex"

    try:
        status, body = github_api_call(
            "POST",
            f"/repos/{owner}/{repo}/dispatches",
            payload={
                "event_type": "graph-pushed",
                "client_payload": {
                    "tag": version_tag,
                    "registry": registry,
                    "commit": git_info.get("commit", ""),
                },
            },
        )
    except GitHubRestError:
        return
    except Exception as e:
        click.echo(f"Warning: graph-quality dispatch skipped: {e}", err=True)
        return

    if status in {202, 204, 200}:
        click.echo("✓ Dispatched graph-quality CI")
    else:
        click.echo(
            f"Warning: graph-quality dispatch failed: "
            f"{github_error_detail(status, body)}",
            err=True,
        )


# ============================================================================
# GitHub REST API client
# ============================================================================


class GitHubRestError(RuntimeError):
    """A GitHub REST call did not return a success status."""


_REST_TIMEOUT_SECONDS = 30


def resolve_api_token(token: str | None = None) -> str:
    """Resolve the token every GitHub REST call authenticates with.

    The API-scoped variables come first because a workflow or a shell that
    exports one has named the identity the call should carry; the registry
    token and the local credential store are the fallbacks.
    """
    if token:
        return token
    for variable in ("GITHUB_TOKEN", "GH_TOKEN"):
        value = os.environ.get(variable)
        if value:
            return value
    try:
        return resolve_token(None)
    except Exception as exc:  # click.ClickException when nothing is configured
        raise GitHubRestError(
            "no GitHub token is available for the REST API: set GITHUB_TOKEN "
            "or authenticate the local GitHub credential store"
        ) from exc


def _github_request(
    method: str,
    url: str,
    *,
    payload: dict | list | None = None,
    token: str | None = None,
) -> tuple[int, Any, dict[str, str]]:
    """Issue one GitHub REST call and return ``(status, body, headers)``.

    This is the only place in the codebase that builds an HTTP request against
    the GitHub API. A non-success status is returned rather than raised so each
    caller can name the resource it failed on; only a transport-level failure
    escapes.
    """
    import urllib.error
    import urllib.request

    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Authorization", f"Bearer {resolve_api_token(token)}")
    request.add_header("Accept", "application/vnd.github+json")
    request.add_header("X-GitHub-Api-Version", "2022-11-28")
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=_REST_TIMEOUT_SECONDS) as response:
            body = response.read().decode()
            return (
                response.status,
                json.loads(body) if body else None,
                dict(response.headers),
            )
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode() if exc.fp else ""
        try:
            return exc.code, json.loads(raw) if raw else None, {}
        except json.JSONDecodeError:
            return exc.code, {"message": raw}, {}


def github_api_call(
    method: str,
    path: str,
    *,
    payload: dict | list | None = None,
    token: str | None = None,
) -> tuple[int, Any]:
    """Call one GitHub REST endpoint and return ``(status, decoded body)``."""
    status, body, _ = _github_request(
        method, f"{GITHUB_API}{path}", payload=payload, token=token
    )
    return status, body


def github_error_detail(status: int, body: Any) -> str:
    """Render what GitHub said about a rejected call, status included."""
    text = ""
    if isinstance(body, dict):
        text = str(body.get("message") or "")
        reasons = [
            str(row.get("message") or row) if isinstance(row, dict) else str(row)
            for row in body.get("errors") or []
        ]
        if reasons:
            text = f"{text}: {'; '.join(reasons)}" if text else "; ".join(reasons)
    elif body:
        text = str(body)
    return f"HTTP {status} {text}".strip()


def github_api_request(
    path: str,
    token: str | None = None,
    method: str = "GET",
    *,
    payload: dict | list | None = None,
) -> tuple[int, dict | list | None]:
    """Make a GitHub REST API request. Returns (status_code, json_body)."""
    return github_api_call(method, path, payload=payload, token=token)


def github_api_paginated(
    path: str,
    token: str | None = None,
) -> tuple[int, list]:
    """Fetch all pages from a paginated GitHub API endpoint."""
    all_items: list = []
    separator = "&" if "?" in path else "?"
    url = f"{GITHUB_API}{path}{separator}per_page=100"

    while url:
        status, body, headers = _github_request("GET", url, token=token)
        if status >= 400:
            err = body if body is not None else {}
            return status, err if isinstance(err, list) else [err]
        if not isinstance(body, list):
            return status, all_items
        all_items.extend(body)

        url = None
        for part in headers.get("Link", "").split(","):
            if 'rel="next"' in part:
                url = part.split("<")[1].split(">")[0]

    return 200, all_items


def resolve_token(token: str | None) -> str:
    """Resolve a GitHub token from argument, env var, or gh CLI."""
    if token:
        return token

    # Try GHCR_TOKEN env var
    env_token = os.environ.get("GHCR_TOKEN")
    if env_token:
        return env_token

    # Fall back to gh auth token
    result = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
    if result.returncode == 0 and result.stdout.strip():
        return result.stdout.strip()

    raise click.ClickException(
        "No GitHub token found. Provide --token, set GHCR_TOKEN,"
        " or run 'gh auth login'."
    )


def get_ghcr_owner_and_type(registry: str, token: str) -> tuple[str, str]:
    """Extract the owner and API type from a GHCR registry string.

    Returns (owner, api_type) where api_type is 'orgs' or 'users'.
    """
    # registry is like "ghcr.io/owner-name"
    parts = registry.split("/")
    owner = parts[-1] if len(parts) >= 2 else parts[0]

    status, _ = github_api_request(f"/orgs/{owner}", token)
    api_type = "orgs" if status == 200 else "users"
    return owner, api_type


def list_package_versions(
    registry: str,
    token: str | None = None,
    pkg_name: str = "iter-codex-graph",
) -> list[dict]:
    """Return the registry's package-version records for one exact package.

    A registry that holds no package under the name answers with an empty
    list, the same way ``get_package_visibility`` reads absence in this
    module. Callers that must tell absence from an error therefore read the
    empty list as "no such package" rather than catching an exception.
    """
    resolved = resolve_token(token)
    owner, api_type = get_ghcr_owner_and_type(registry, resolved)
    path = f"/{api_type}/{owner}/packages/container/{pkg_name}/versions"
    status, data = github_api_paginated(path, resolved)

    if status == 404:
        return []
    if status == 403:
        message = ""
        if data and isinstance(data[0], dict):
            message = data[0].get("message", "")
        raise click.ClickException(
            f"Permission denied listing package versions: {message}{SCOPE_FIX_HINT}"
        )
    if status != 200:
        message = ""
        if data and isinstance(data[0], dict):
            message = data[0].get("message", "")
        raise click.ClickException(
            f"Failed to query package versions (HTTP {status}): {message}"
        )
    return [item for item in data if isinstance(item, dict)]


def get_package_version_id(
    owner: str,
    api_type: str,
    tag: str,
    token: str,
    pkg_name: str = "iter-codex-graph",
) -> int | None:
    """Find the GHCR package version ID for a given tag."""
    path = f"/{api_type}/{owner}/packages/container/{pkg_name}/versions"
    status, data = github_api_paginated(path, token)

    if status == 403:
        msg = ""
        if isinstance(data, list) and data:
            msg = data[0].get("message", "") if isinstance(data[0], dict) else ""
        click.echo(f"  Permission denied listing package versions: {msg}", err=True)
        click.echo(SCOPE_FIX_HINT, err=True)
        return None

    if status != 200:
        msg = ""
        if isinstance(data, list) and data:
            msg = (
                data[0].get("message", "")
                if isinstance(data[0], dict)
                else str(data[0])
            )
        click.echo(
            f"  Failed to query package versions (HTTP {status}): {msg}", err=True
        )
        return None

    if not isinstance(data, list):
        click.echo("  Unexpected API response format", err=True)
        return None

    for version in data:
        tags = version.get("metadata", {}).get("container", {}).get("tags", [])
        if tag in tags:
            return version["id"]

    return None


def delete_tag(
    registry: str,
    tag: str,
    token: str | None = None,
    pkg_name: str = "iter-codex-graph",
) -> bool:
    """Delete a specific tag from GHCR using the GitHub Packages API.

    GHCR does not support the OCI manifest delete endpoint (`oras manifest
    delete` returns "unsupported: The operation is unsupported"). We use
    the GitHub REST API directly to find and delete the package version.
    """
    resolved = resolve_token(token)
    owner, api_type = get_ghcr_owner_and_type(registry, resolved)
    version_id = get_package_version_id(owner, api_type, tag, resolved, pkg_name)

    if version_id is None:
        click.echo(f"  Could not find version for tag: {tag}", err=True)
        return False

    path = f"/{api_type}/{owner}/packages/container/{pkg_name}/versions/{version_id}"
    status, resp = github_api_request(path, resolved, method="DELETE")

    if status == 403:
        msg = resp.get("message", "") if isinstance(resp, dict) else ""
        click.echo(f"  Permission denied deleting {tag}: {msg}", err=True)
        click.echo(SCOPE_FIX_HINT, err=True)
        return False

    if status not in (200, 204):
        msg = resp.get("message", "") if isinstance(resp, dict) else str(resp)
        click.echo(f"  Failed to delete {tag} (HTTP {status}): {msg}", err=True)
        return False

    return True


# ============================================================================
# Package visibility
# ============================================================================


def get_package_visibility(
    registry: str,
    pkg_name: str,
    token: str | None = None,
) -> str | None:
    """Return the registry's own report of a container package's visibility.

    Returns ``"private"`` or ``"public"``, or ``None`` when the registry has
    no such package. A package's visibility is what the registry serves, not
    what the pusher asked for, so this is the value a private-content check
    records.
    """
    resolved = resolve_token(token)
    owner, api_type = get_ghcr_owner_and_type(registry, resolved)
    status, body = github_api_call(
        "GET",
        f"/{api_type}/{owner}/packages/container/{pkg_name}",
        token=resolved,
    )
    if status == 404:
        return None
    if status != 200:
        raise click.ClickException(
            f"Failed to read visibility of {registry}/{pkg_name} "
            f"({github_error_detail(status, body)})"
        )
    visibility = body.get("visibility") if isinstance(body, dict) else None
    return visibility if isinstance(visibility, str) else None


def set_package_visibility(
    registry: str,
    pkg_name: str,
    visibility: str,
    token: str | None = None,
) -> str | None:
    """Set a container package's visibility and return the registry's report.

    The returned value is read back after the write, so a private report means
    the registry now serves the package as private rather than that the write
    was accepted.
    """
    resolved = resolve_token(token)
    owner, api_type = get_ghcr_owner_and_type(registry, resolved)
    status, body = github_api_call(
        "PATCH",
        f"/{api_type}/{owner}/packages/container/{pkg_name}",
        payload={"visibility": visibility},
        token=resolved,
    )
    if status not in (200, 204):
        raise click.ClickException(
            f"Failed to set visibility of {registry}/{pkg_name} to {visibility} "
            f"({github_error_detail(status, body)})"
        )
    return get_package_visibility(registry, pkg_name, token=resolved)


def require_private_package(
    registry: str,
    pkg_name: str,
    token: str | None = None,
    *,
    set_private: bool = True,
) -> str:
    """Make sure a container package is private and return the registry's report.

    A package that carries ITER-internal content must never be publicly
    readable. With ``set_private`` the visibility is set first; either way the
    value returned is the registry's own report and a public one raises.
    """
    visibility = get_package_visibility(registry, pkg_name, token=token)
    if visibility is None:
        raise click.ClickException(
            f"Package {registry}/{pkg_name} does not exist in the registry"
        )
    if visibility != "private" and set_private:
        visibility = set_package_visibility(registry, pkg_name, "private", token=token)
    if visibility != "private":
        raise click.ClickException(
            f"Package {registry}/{pkg_name} is {visibility!r}; "
            "ITER-internal content must not be published publicly"
        )
    return visibility


# ============================================================================
# Facility-content decision
# ============================================================================


@lru_cache(maxsize=1)
def facility_owned_labels() -> frozenset[str]:
    """Node labels whose nodes carry a ``facility_id``, derived from the schema.

    A Data-Dictionary-only dump is produced by deleting every node that has a
    ``facility_id``, so the labels that make a dump facility-bearing are the
    same rule stated positively. Deriving them from the schema keeps the push
    check and the export filter reading one definition.
    """
    from iter_codex.graph.schema import GraphSchema

    schema = GraphSchema()
    return frozenset(
        label
        for label in schema.node_labels
        if "facility_id" in schema.get_required_fields(label)
    )


def dump_holds_facility_content(label_counts: Mapping[str, int] | None) -> bool:
    """Whether an archive's recorded label set names any facility-owned node.

    *label_counts* is what the archive's own manifest recorded for the dump it
    wrote, so the answer comes from the dump rather than from the flags the
    push happened to carry. An absent or unreadable label set answers True:
    a scope that cannot be read cannot clear a facility package.
    """
    if not label_counts:
        return True
    owned = facility_owned_labels()
    return any(label in owned and count > 0 for label, count in label_counts.items())
