"""The build hook anchors the project root to its own location.

The hook is loaded by a build backend whose working directory is not the
project tree, so a ``Path(".")`` root resolves wherever the build happened to
start. ``_package_root`` must fall back to the hook file's own directory, and
must prefer the backend-supplied ``root`` when one is present.
"""

from pathlib import Path

import hatch_build_hooks
from hatch_build_hooks import CustomBuildHook


class _RootedHook(CustomBuildHook):
    """A hook carrying the value hatchling would supply as ``root``."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @property
    def root(self) -> Path:
        return self._root


def _hook_without_backend(root: str | None = None) -> CustomBuildHook:
    if root is not None:
        return _RootedHook(Path(root))
    return CustomBuildHook.__new__(CustomBuildHook)


def test_project_root_follows_the_hook_location_not_the_cwd(tmp_path, monkeypatch):
    """A caller in an unrelated directory still gets the project tree."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "marker-only-in-the-cwd").write_text("x\n", encoding="utf-8")

    resolved = _hook_without_backend()._package_root()

    assert resolved == Path(hatch_build_hooks.__file__).resolve().parent
    assert resolved != tmp_path.resolve()


def test_project_root_prefers_the_backend_supplied_root(tmp_path):
    """hatchling's own ``root`` wins over the file-relative fallback."""
    resolved = _hook_without_backend(root=str(tmp_path))._package_root()

    assert resolved == tmp_path.resolve()
