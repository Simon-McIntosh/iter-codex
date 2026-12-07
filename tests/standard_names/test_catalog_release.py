"""Version arithmetic for the ISNC catalog release — including batch RCs.

A release cut against a review batch carries the batch identity in the version
itself as semver **build metadata** (``v0.2.0rc65+<label>``). These tests pin:

* the sanitizer that turns a manifest name into a legal build-metadata string;
* that the tag grammar, state detection, and RC arithmetic all see a batch RC
  (before this, ``v0.2.0rc65+label`` did not match the tag grammar at all, so
  state detection skipped it and the next release silently reused rc65);
* that build metadata never affects precedence and never lands on a stable tag.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import click
import pytest
import yaml

from iter_codex.standard_names.catalog_release import (
    GitHubRestError,
    PublicGrammarEvidence,
    PublicGrammarFinding,
    ReviewPreviewLinkInvariantError,
    _closed_pr_heads,
    _evaluate_public_grammar_evidence,
    _format_tag,
    _get_semver_tags,
    _GitHubClient,
    _parse_build,
    _parse_version,
    batch_build_metadata,
    check_public_grammar_release,
    compute_next_version,
    detect_state,
    run_release,
    sanitize_build_metadata,
)
from iter_codex.standard_names.export import _write_manifest


def _git(*args, cwd):
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    )


@pytest.fixture
def tagged_repo(tmp_path):
    """A repo with one commit; each test adds whatever tags it needs."""
    work = tmp_path / "isnc"
    work.mkdir()
    _git("init", "-q", "-b", "main", cwd=work)
    _git("config", "user.email", "t@t", cwd=work)
    _git("config", "user.name", "t", cwd=work)
    (work / "README.md").write_text("x\n")
    _git("add", "README.md", cwd=work)
    _git("commit", "-qm", "init", cwd=work)
    return work


@pytest.mark.real_grammar_version
def test_manifest_stamps_the_loaded_grammar_checkout_identity(
    tagged_repo, tmp_path, monkeypatch, caplog
):
    """The catalog names the checked-out grammar, not stale editable metadata."""
    import imas_standard_names

    package = tagged_repo / "imas_standard_names"
    package.mkdir()
    module = package / "__init__.py"
    module.write_text("\n", encoding="utf-8")
    _git("add", "imas_standard_names/__init__.py", cwd=tagged_repo)
    _git("commit", "-qm", "add grammar package", cwd=tagged_repo)
    _git("tag", "-a", "v0.9.0", "-m", "release", cwd=tagged_repo)
    monkeypatch.setattr(imas_standard_names, "__file__", str(module))
    monkeypatch.setattr(
        imas_standard_names,
        "__version__",
        "0.8.1.dev32+g12b557363",
    )

    _write_manifest(
        tmp_path,
        cocos_convention=17,
        candidate_count=0,
        published_count=0,
        excluded_below_score_count=0,
        excluded_unreviewed_count=0,
        min_score_applied=0.65,
        min_description_score_applied=None,
        include_unreviewed=False,
    )

    manifest = yaml.safe_load((tmp_path / "catalog.yml").read_text())
    assert manifest["grammar_version"] == "0.9.0"
    assert manifest["isn_model_version"] == "0.9.0"
    assert "disagrees with installed distribution version" in caplog.text


def _passing_public_grammar_evidence() -> PublicGrammarEvidence:
    return PublicGrammarEvidence(
        checkout=Path("/grammar"),
        tag="v0.9.0",
        checkout_clean=True,
        tag_annotated=True,
        tag_final_release=True,
        upstream_tag_present=True,
        package_index_release_present=True,
    )


@pytest.mark.parametrize(
    ("evidence", "failed_check", "message_fragment"),
    [
        (
            replace(_passing_public_grammar_evidence(), checkout_clean=False),
            "checkout_identity",
            "uncommitted modifications",
        ),
        (
            replace(
                _passing_public_grammar_evidence(),
                tag="v0.9.0rc1",
                tag_final_release=False,
            ),
            "final_release_tag",
            "not a plain major.minor.patch release",
        ),
        (
            replace(_passing_public_grammar_evidence(), upstream_tag_present=False),
            "upstream_tag",
            "not present on the upstream remote",
        ),
        (
            replace(
                _passing_public_grammar_evidence(),
                package_index_release_present=False,
            ),
            "package_index_release",
            "not published as a final release",
        ),
    ],
)
def test_each_public_grammar_assertion_reports_its_own_failure(
    evidence, failed_check, message_fragment, tagged_repo, monkeypatch
):
    findings = _evaluate_public_grammar_evidence(evidence)
    failed = [finding for finding in findings if not finding.passed]

    assert len(failed) == 1
    assert failed[0].check == failed_check
    assert message_fragment in failed[0].message

    _isolate_release_preflight(monkeypatch)
    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release.check_public_grammar_release",
        lambda: findings,
    )
    report = run_release(
        tagged_repo,
        "upstream release",
        bump="minor",
        final=True,
        remote="upstream",
    )
    assert report.errors == [failed[0].message]


def test_unreachable_package_index_fails_closed(tagged_repo, tmp_path, monkeypatch):
    _git("tag", "-a", "v0.9.0", "-m", "release", cwd=tagged_repo)
    upstream = tmp_path / "upstream.git"
    _git("init", "--bare", str(upstream), cwd=tmp_path)
    _git("remote", "add", "upstream", str(upstream), cwd=tagged_repo)
    _git("push", "upstream", "refs/tags/v0.9.0", cwd=tagged_repo)
    monkeypatch.setattr(
        "iter_codex.standard_names.export.loaded_grammar_checkout",
        lambda: tagged_repo,
    )

    def unreachable_index(*, timeout=5.0):
        raise OSError("timed out")

    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release._read_package_index_versions",
        unreachable_index,
    )

    findings = check_public_grammar_release()

    assert [finding.passed for finding in findings[:3]] == [True, True, True]
    assert findings[3].passed is False
    assert "package index is unreachable" in findings[3].message
    assert "unknown is not permission" in findings[3].message


def _isolate_release_preflight(monkeypatch):
    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release._check_on_main", lambda _path: None
    )
    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release._check_clean_tree",
        lambda _path, **_kwargs: [],
    )
    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release._check_synced",
        lambda _path, _remote, **_kwargs: [],
    )
    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release.compute_next_version",
        lambda *_args, **_kwargs: ("v1.0.0", "1.0.0"),
    )
    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release._tag_exists",
        lambda *_args, **_kwargs: True,
    )


def _stand_in_remote(repo: Path, tmp_path: Path) -> Path:
    """A local bare repository standing in for the release remote."""
    remote = tmp_path / "origin.git"
    _git("init", "--bare", str(remote), cwd=tmp_path)
    _git("remote", "add", "origin", str(remote), cwd=repo)
    _git("push", "-q", "origin", "main", cwd=repo)
    return remote


def _detached_worktree(repo: Path, tmp_path: Path) -> Path:
    """A worktree with no checked-out branch, at a head merged into main."""
    wt = tmp_path / "wt"
    _git("worktree", "add", "--detach", str(wt), "main", cwd=repo)
    assert _git("branch", "--show-current", cwd=wt).stdout.strip() == ""
    return wt


def _staging_with_catalog(tmp_path: Path) -> Path:
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "catalog.yml").write_text("names: []\n", encoding="utf-8")
    return staging


class _SilentPublisher:
    """Publish nothing: the cut tags the revision already checked out."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(errors=[], files_copied=0, commit_sha=None)


class _CommittingPublisher:
    """Publish a change, so the cut has a commit of its own to deliver."""

    def __init__(self) -> None:
        self.relpath = "RELEASED.md"

    def __call__(self, *, isnc_path, **kwargs):
        path = Path(isnc_path)
        (path / self.relpath).write_text("catalog\n", encoding="utf-8")
        _git("add", self.relpath, cwd=path)
        _git("commit", "-qm", "release catalog", cwd=path)
        sha = _git("rev-parse", "HEAD", cwd=path).stdout.strip()
        return SimpleNamespace(errors=[], files_copied=1, commit_sha=sha)


class _SilentGitHub:
    def create_pull_request(self, **_kwargs):
        raise AssertionError("an RC cut must not open a pull request")


def _prepare_cut(repo: Path, monkeypatch, tag: str = "v1.0.0rc1") -> None:
    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release.compute_next_version",
        lambda *_args, **_kwargs: (tag, tag.lstrip("v")),
    )


def test_a_release_cut_from_a_detached_worktree_creates_the_tag(
    tagged_repo, tmp_path, monkeypatch
):
    """A worktree head merged into main is admitted and the tag is created."""
    _stand_in_remote(tagged_repo, tmp_path)
    wt = _detached_worktree(tagged_repo, tmp_path)
    staging = _staging_with_catalog(tmp_path)
    publisher = _SilentPublisher()
    _prepare_cut(tagged_repo, monkeypatch)

    rehearsal = run_release(
        wt,
        "candidate",
        bump="minor",
        remote="origin",
        skip_export=True,
        staging_dir=staging,
        publisher=publisher,
        github_client=_SilentGitHub(),
        dry_run=True,
    )

    assert rehearsal.errors == []
    assert rehearsal.git_tag == "v1.0.0rc1"
    assert _git("tag", "-l", "v1.0.0rc1", cwd=wt).stdout.strip() == ""

    report = run_release(
        wt,
        "candidate",
        bump="minor",
        remote="origin",
        skip_export=True,
        staging_dir=staging,
        publisher=publisher,
        github_client=_SilentGitHub(),
    )

    assert report.errors == []
    assert report.git_tag == "v1.0.0rc1"
    assert report.pushed is True
    assert _git("tag", "-l", "v1.0.0rc1", cwd=wt).stdout.strip() == "v1.0.0rc1"
    pushed = _git("ls-remote", "--tags", "origin", "refs/tags/v1.0.0rc1", cwd=wt)
    assert pushed.stdout.strip(), "the tag reached the stand-in remote"


def test_a_release_cut_that_commits_delivers_its_commit_to_the_remote_main(
    tagged_repo, tmp_path, monkeypatch
):
    """The commit the cut made is what lands on main, and what the tag names."""
    remote = _stand_in_remote(tagged_repo, tmp_path)
    wt = _detached_worktree(tagged_repo, tmp_path)
    staging = _staging_with_catalog(tmp_path)
    _prepare_cut(tagged_repo, monkeypatch)

    report = run_release(
        wt,
        "candidate",
        bump="minor",
        remote="origin",
        skip_export=True,
        staging_dir=staging,
        publisher=_CommittingPublisher(),
        github_client=_SilentGitHub(),
    )

    assert report.errors == []
    released = report.commit_sha
    assert released, "the publisher reported the commit it made"
    assert _git("rev-parse", "HEAD", cwd=wt).stdout.strip() == released

    remote_main = _git("rev-parse", "refs/heads/main", cwd=remote).stdout.strip()
    assert remote_main == released, "the release commit reached the remote's main"

    tagged = _git(
        "rev-parse", "refs/tags/v1.0.0rc1^{commit}", cwd=remote
    ).stdout.strip()
    assert tagged == released, "the tag names the release commit"


def test_a_release_cut_from_an_unmerged_detached_head_is_refused(
    tagged_repo, tmp_path, monkeypatch
):
    """A detached head carrying commits main has never seen is refused."""
    _stand_in_remote(tagged_repo, tmp_path)
    wt = _detached_worktree(tagged_repo, tmp_path)
    (wt / "unreviewed.txt").write_text("not on main\n", encoding="utf-8")
    _git("add", "unreviewed.txt", cwd=wt)
    _git("commit", "-qm", "unreviewed work", cwd=wt)
    staging = _staging_with_catalog(tmp_path)
    publisher = _SilentPublisher()
    _prepare_cut(tagged_repo, monkeypatch)

    report = run_release(
        wt,
        "candidate",
        bump="minor",
        remote="origin",
        skip_export=True,
        staging_dir=staging,
        publisher=publisher,
        github_client=_SilentGitHub(),
    )

    assert len(report.errors) == 1
    assert "detached head" in report.errors[0]
    assert report.git_tag == ""
    assert _git("tag", "-l", cwd=wt).stdout.strip() == ""
    assert publisher.calls == []


def test_the_catalog_guard_accepts_a_detached_head_merged_into_main(
    tagged_repo, tmp_path
):
    from iter_codex.standard_names.catalog_release import _check_on_main

    wt = _detached_worktree(tagged_repo, tmp_path)

    _check_on_main(wt)


def test_the_cli_guard_accepts_a_detached_head_merged_into_main(
    tagged_repo, tmp_path, monkeypatch
):
    from iter_codex.cli.release import _check_on_main

    wt = _detached_worktree(tagged_repo, tmp_path)
    monkeypatch.chdir(wt)

    _check_on_main()


def test_the_catalog_guard_refuses_an_unmerged_detached_head(tagged_repo, tmp_path):
    from iter_codex.standard_names.catalog_release import _check_on_main

    wt = _detached_worktree(tagged_repo, tmp_path)
    (wt / "unreviewed.txt").write_text("not on main\n", encoding="utf-8")
    _git("add", "unreviewed.txt", cwd=wt)
    _git("commit", "-qm", "unreviewed work", cwd=wt)

    with pytest.raises(ValueError, match="detached head"):
        _check_on_main(wt)


def test_the_cli_guard_refuses_an_unmerged_detached_head(
    tagged_repo, tmp_path, monkeypatch
):
    from iter_codex.cli.release import _check_on_main

    wt = _detached_worktree(tagged_repo, tmp_path)
    (wt / "unreviewed.txt").write_text("not on main\n", encoding="utf-8")
    _git("add", "unreviewed.txt", cwd=wt)
    _git("commit", "-qm", "unreviewed work", cwd=wt)
    monkeypatch.chdir(wt)

    with pytest.raises(click.ClickException, match="not merged"):
        _check_on_main()


def test_release_targeting_origin_does_not_run_the_public_grammar_gate(
    tagged_repo, monkeypatch
):
    _isolate_release_preflight(monkeypatch)

    def unexpected_gate():
        raise AssertionError("origin release reached the upstream-only grammar gate")

    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release.check_public_grammar_release",
        unexpected_gate,
    )

    report = run_release(
        tagged_repo,
        "candidate",
        bump="minor",
        remote="origin",
    )

    assert report.preflight_findings == []
    assert report.errors == ["Tag v1.0.0 already exists"]


def test_upstream_dry_run_reports_failed_grammar_findings_without_blocking(
    tagged_repo, monkeypatch
):
    _isolate_release_preflight(monkeypatch)
    findings = [
        PublicGrammarFinding(
            check="checkout_identity",
            passed=False,
            message="Grammar checkout identity failed: synthetic refusal",
        )
    ]
    monkeypatch.setattr(
        "iter_codex.standard_names.catalog_release.check_public_grammar_release",
        lambda: findings,
    )

    report = run_release(
        tagged_repo,
        "upstream rehearsal",
        bump="minor",
        final=True,
        remote="upstream",
        dry_run=True,
    )

    assert report.preflight_findings == [findings[0].to_dict()]
    assert report.errors == ["Tag v1.0.0 already exists"]


# ---------------------------------------------------------------------------
# The sanitizer
# ---------------------------------------------------------------------------


class TestSanitizeBuildMetadata:
    def test_underscores_become_hyphens(self):
        assert sanitize_build_metadata("west_task_2e") == "west-task-2e"

    def test_already_legal_label_is_preserved(self):
        assert sanitize_build_metadata("west-task-2e") == "west-task-2e"

    def test_dots_are_legal_identifier_separators(self):
        assert sanitize_build_metadata("west.task.2e") == "west.task.2e"

    def test_case_is_folded(self):
        assert sanitize_build_metadata("WEST_Task_2E") == "west-task-2e"

    def test_illegal_characters_collapse_to_a_single_hyphen(self):
        assert sanitize_build_metadata("west/task (2e)!") == "west-task-2e"

    def test_leading_and_trailing_separators_are_stripped(self):
        assert sanitize_build_metadata("__west__") == "west"
        assert sanitize_build_metadata("..west..") == "west"

    def test_empty_input_is_an_error(self):
        with pytest.raises(ValueError):
            sanitize_build_metadata("")

    def test_all_illegal_input_is_an_error(self):
        with pytest.raises(ValueError):
            sanitize_build_metadata("///")

    def test_output_is_legal_semver_build_metadata(self):
        label = sanitize_build_metadata("WEST task_2e/v3 (final)")
        assert all(c.isalnum() or c in "-." for c in label)
        assert not label.startswith((".", "-"))
        assert not label.endswith((".", "-"))


class TestBatchBuildMetadata:
    def test_derived_from_the_manifest_name_field(self, tmp_path):
        p = tmp_path / "somefile.yaml"
        p.write_text("kind: sn_sources\nname: demo_batch\n", encoding="utf-8")
        assert batch_build_metadata(p) == "demo-batch"

    def test_falls_back_to_the_filename_stem(self, tmp_path):
        p = tmp_path / "fallback_batch.yaml"
        p.write_text("kind: sn_sources\n", encoding="utf-8")
        assert batch_build_metadata(p) == "fallback-batch"

    def test_frozen_artifact_double_suffix_stem_is_usable(self, tmp_path):
        p = tmp_path / "v0.2.0rc65+demo.sn_names.yaml"
        p.write_text("kind: sn_names\nname: review-v0-2-0rc65\n", encoding="utf-8")
        assert batch_build_metadata(p) == "review-v0-2-0rc65"

    def test_unusable_name_and_stem_raise(self, tmp_path):
        p = tmp_path / "---.yaml"
        p.write_text("kind: sn_sources\nname: '///'\n", encoding="utf-8")
        with pytest.raises(ValueError):
            batch_build_metadata(p)

    def test_a_committed_manifest_yields_its_declared_name(self):
        manifests = (
            Path(__file__).resolve().parents[2]
            / "iter_codex"
            / "standard_names"
            / "manifests"
        )
        checked = 0
        for candidate in sorted(manifests.glob("*.yaml")):
            doc = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or not doc.get("name"):
                continue
            assert batch_build_metadata(candidate) == sanitize_build_metadata(
                doc["name"]
            )
            checked += 1
        assert checked, "no committed manifest declares a name"


# ---------------------------------------------------------------------------
# Tag grammar
# ---------------------------------------------------------------------------


class TestTagGrammar:
    def test_plain_and_rc_tags_still_parse(self):
        assert _parse_version("v1.2.3") == (1, 2, 3, None)
        assert _parse_version("v0.2.0rc65") == (0, 2, 0, 65)

    def test_batch_rc_tag_parses(self):
        assert _parse_version("v0.2.0rc65+west-task-2e") == (0, 2, 0, 65)
        assert _parse_build("v0.2.0rc65+west-task-2e") == "west-task-2e"

    def test_no_build_metadata_reads_as_none(self):
        assert _parse_build("v0.2.0rc65") is None

    def test_malformed_tags_are_rejected(self):
        for bad in (
            "0.2.0rc1",
            "v0.2rc1",
            "v0.2.0-rc1",
            "v0.2.0rc1+",
            "v0.2.0rc1+a b",
            "v0.2.0rc1+a_b",
            "v0.3.0-rc1-w40-corpus",
        ):
            with pytest.raises(ValueError):
                _parse_version(bad)

    def test_format_round_trips_build_metadata(self):
        tag = _format_tag(0, 2, 0, 65, build="west-task-2e")
        assert tag == "v0.2.0rc65+west-task-2e"
        assert _parse_version(tag) == (0, 2, 0, 65)
        assert _parse_build(tag) == "west-task-2e"

    def test_a_stable_tag_can_never_carry_build_metadata(self):
        with pytest.raises(ValueError):
            _format_tag(1, 0, 0, None, build="west-task-2e")


# ---------------------------------------------------------------------------
# State detection + precedence
# ---------------------------------------------------------------------------


class TestDetectState:
    def test_batch_rc_is_the_detected_latest(self, tagged_repo):
        _git("tag", "v0.2.0rc64", cwd=tagged_repo)
        _git("tag", "v0.2.0rc65+west-task-2e", cwd=tagged_repo)
        info = detect_state(tagged_repo)
        assert info["state"] == "rc"
        assert info["tag"] == "v0.2.0rc65+west-task-2e"
        assert (info["major"], info["minor"], info["patch"], info["rc"]) == (
            0,
            2,
            0,
            65,
        )
        assert info["build"] == "west-task-2e"

    def test_plain_rc_reports_no_build_metadata(self, tagged_repo):
        _git("tag", "v0.2.0rc65", cwd=tagged_repo)
        assert detect_state(tagged_repo)["build"] is None

    def test_build_metadata_does_not_change_precedence(self, tagged_repo):
        _git("tag", "v0.2.0rc65+aaa", cwd=tagged_repo)
        _git("tag", "v0.2.0rc66", cwd=tagged_repo)
        assert _get_semver_tags(cwd=tagged_repo)[0] == "v0.2.0rc66"

    def test_rc_ordering_is_numeric_not_lexical(self, tagged_repo):
        _git("tag", "v0.2.0rc9", cwd=tagged_repo)
        _git("tag", "v0.2.0rc65+aaa", cwd=tagged_repo)
        assert _get_semver_tags(cwd=tagged_repo)[0] == "v0.2.0rc65+aaa"

    def test_labelled_and_bare_rc_share_one_precedence_rank(self, tagged_repo):
        _git("tag", "v0.2.0rc65+aaa", cwd=tagged_repo)
        _git("tag", "v0.2.0rc65", cwd=tagged_repo)
        _git("tag", "v0.2.0rc64", cwd=tagged_repo)
        tags = _get_semver_tags(cwd=tagged_repo)
        # Equal precedence: both rc65 forms rank above rc64, in either order.
        assert set(tags[:2]) == {"v0.2.0rc65+aaa", "v0.2.0rc65"}
        assert tags[2] == "v0.2.0rc64"
        # Whichever is picked, the arithmetic is identical.
        assert detect_state(tagged_repo)["rc"] == 65

    def test_legacy_suffixed_tags_are_still_ignored(self, tagged_repo):
        _git("tag", "v0.3.0-rc1-w40-corpus", cwd=tagged_repo)
        _git("tag", "v0.2.0rc65+aaa", cwd=tagged_repo)
        assert _get_semver_tags(cwd=tagged_repo) == ["v0.2.0rc65+aaa"]


# ---------------------------------------------------------------------------
# RC arithmetic
# ---------------------------------------------------------------------------


class TestComputeNextVersion:
    def test_next_rc_continues_the_counter_past_a_batch_rc(self, tagged_repo):
        """A batch RC must advance the counter, not be skipped over.

        If the batch tag is invisible to the tag grammar, state detection falls
        back to the previous bare RC and the next release re-mints an RC number
        that already has a tag.
        """
        _git("tag", "v0.2.0rc64", cwd=tagged_repo)
        _git("tag", "v0.2.0rc65+west-task-2e", cwd=tagged_repo)
        tag, version = compute_next_version(tagged_repo, None)
        assert tag == "v0.2.0rc66"
        assert version == "0.2.0rc66"

    def test_next_batch_rc_carries_the_new_label_not_the_old(self, tagged_repo):
        _git("tag", "v0.2.0rc65+west-task-2e", cwd=tagged_repo)
        tag, version = compute_next_version(tagged_repo, None, build="other-batch")
        assert tag == "v0.2.0rc66+other-batch"
        assert version == "0.2.0rc66+other-batch"

    def test_final_from_a_batch_rc_drops_the_metadata(self, tagged_repo):
        _git("tag", "v0.2.0rc65+west-task-2e", cwd=tagged_repo)
        tag, _ = compute_next_version(tagged_repo, None, final=True)
        assert tag == "v0.2.0"

    def test_final_refuses_build_metadata(self, tagged_repo):
        _git("tag", "v0.2.0rc65", cwd=tagged_repo)
        with pytest.raises(ValueError):
            compute_next_version(tagged_repo, None, final=True, build="west-task-2e")

    def test_bump_from_a_batch_rc_restarts_at_rc1(self, tagged_repo):
        _git("tag", "v0.2.0", cwd=tagged_repo)
        _git("tag", "v0.2.0rc65+west-task-2e", cwd=tagged_repo)
        tag, _ = compute_next_version(tagged_repo, "minor", build="west-task-2e")
        assert tag == "v0.3.0rc1+west-task-2e"

    def test_first_release_can_carry_a_label(self, tagged_repo):
        tag, _ = compute_next_version(tagged_repo, "minor", build="west-task-2e")
        assert tag == "v0.1.0rc1+west-task-2e"

    def test_non_batch_release_is_unchanged(self, tagged_repo):
        """Regression guard: no label anywhere when no batch is given."""
        _git("tag", "v0.2.0rc65", cwd=tagged_repo)
        tag, version = compute_next_version(tagged_repo, None)
        assert tag == "v0.2.0rc66"
        assert "+" not in tag and "+" not in version


class TestPullRequestTransport:
    """Every pull-request call is a GitHub REST call, never a CLI invocation.

    REST is the transport because the CLI resolves pull-request metadata
    through GraphQL, which fails outright on a repository whose response
    still carries Projects-classic fields.
    """

    def _patch_api(self, monkeypatch, status=200, payload=None):
        calls: list[dict] = []

        def fake_api(method, path, *, payload=None, token=None):
            calls.append({"method": method, "path": path, "payload": payload})
            return status, fake_api.response

        fake_api.response = payload
        monkeypatch.setattr(
            "iter_codex.standard_names.catalog_release._github_api", fake_api
        )
        return calls

    def _forbid_subprocess(self, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError(f"pull-request work shelled out to {args[0]!r}")

        monkeypatch.setattr(
            "iter_codex.standard_names.catalog_release.subprocess.run", fail
        )

    def test_update_patches_the_pull_request_endpoint_with_the_body(self, monkeypatch):
        self._forbid_subprocess(monkeypatch)
        calls = self._patch_api(monkeypatch, payload={"number": 11})

        _GitHubClient(token="t").update_pull_request_body(
            repo="owner/catalog", number=11, body="new body\n\nPreview: https://x/"
        )

        assert calls == [
            {
                "method": "PATCH",
                "path": "/repos/owner/catalog/pulls/11",
                "payload": {"body": "new body\n\nPreview: https://x/"},
            }
        ]

    def test_update_names_the_pull_request_when_the_patch_fails(self, monkeypatch):
        self._patch_api(monkeypatch, status=404, payload={"message": "Not Found"})

        with pytest.raises(ReviewPreviewLinkInvariantError) as excinfo:
            _GitHubClient(token="t").update_pull_request_body(
                repo="owner/catalog", number=11, body="body"
            )

        assert "owner/catalog#11" in str(excinfo.value)
        assert "Not Found" in str(excinfo.value)
        assert "404" in str(excinfo.value)

    def test_read_returns_the_stored_body_from_the_pull_request_endpoint(
        self, monkeypatch
    ):
        self._forbid_subprocess(monkeypatch)
        calls = self._patch_api(monkeypatch, payload={"body": "stored body"})

        body = _GitHubClient(token="t").read_pull_request_body(
            repo="owner/catalog", number=11
        )

        assert body == "stored body"
        assert calls == [
            {"method": "GET", "path": "/repos/owner/catalog/pulls/11", "payload": None}
        ]

    def test_read_treats_a_null_body_as_empty_rather_than_none(self, monkeypatch):
        self._patch_api(monkeypatch, payload={"body": None})

        assert (
            _GitHubClient(token="t").read_pull_request_body(
                repo="owner/catalog", number=11
            )
            == ""
        )

    def test_read_names_the_pull_request_when_the_fetch_fails(self, monkeypatch):
        self._patch_api(monkeypatch, status=403, payload={"message": "Forbidden"})

        with pytest.raises(ReviewPreviewLinkInvariantError) as excinfo:
            _GitHubClient(token="t").read_pull_request_body(
                repo="owner/catalog", number=11
            )

        assert "owner/catalog#11" in str(excinfo.value)
        assert "Forbidden" in str(excinfo.value)

    def test_create_posts_the_pull_request_and_returns_number_and_url(
        self, monkeypatch
    ):
        self._forbid_subprocess(monkeypatch)
        calls = self._patch_api(
            monkeypatch,
            status=201,
            payload={
                "number": 12,
                "html_url": "https://github.com/owner/catalog/pull/12",
            },
        )

        number, url = _GitHubClient(token="t").create_pull_request(
            branch="review/v0.3.0rc2",
            base="main",
            title="candidate",
            body="body",
            repo="owner/catalog",
            head_owner="fork",
        )

        assert (number, url) == (12, "https://github.com/owner/catalog/pull/12")
        assert calls == [
            {
                "method": "POST",
                "path": "/repos/owner/catalog/pulls",
                "payload": {
                    "title": "candidate",
                    "body": "body",
                    "base": "main",
                    "head": "fork:review/v0.3.0rc2",
                },
            }
        ]

    def test_create_reports_what_github_refused(self, monkeypatch):
        self._patch_api(
            monkeypatch,
            status=422,
            payload={
                "message": "Validation Failed",
                "errors": [{"message": "No commits between main and the branch"}],
            },
        )

        with pytest.raises(GitHubRestError) as excinfo:
            _GitHubClient(token="t").create_pull_request(
                branch="review/v0.3.0rc2",
                base="main",
                title="candidate",
                body="body",
                repo="owner/catalog",
                head_owner="fork",
            )

        assert "owner/catalog" in str(excinfo.value)
        assert "fork:review/v0.3.0rc2" in str(excinfo.value)
        assert "No commits between main and the branch" in str(excinfo.value)

    def test_closed_heads_keeps_only_rows_whose_head_is_the_branch(self, monkeypatch):
        self._forbid_subprocess(monkeypatch)
        calls = self._patch_api(
            monkeypatch,
            payload=[
                {"head": {"ref": "review/rc2", "sha": "a" * 40}},
                {"head": {"ref": "review/rc3", "sha": "b" * 40}},
                {"head": {"ref": "review/rc2", "sha": None}},
            ],
        )

        heads = _GitHubClient(token="t").closed_pull_request_heads(
            repo="owner/catalog", branch="review/rc2", head_owner="fork"
        )

        assert heads == {"a" * 40}
        assert calls[0]["method"] == "GET"
        assert calls[0]["path"].startswith("/repos/owner/catalog/pulls?")
        assert "state=closed" in calls[0]["path"]
        assert "head=fork%3Areview%2Frc2" in calls[0]["path"]

    def test_closed_heads_omits_the_head_filter_when_no_owner_is_known(
        self, monkeypatch
    ):
        calls = self._patch_api(monkeypatch, payload=[])

        assert (
            _GitHubClient(token="t").closed_pull_request_heads(
                repo="owner/catalog", branch="review/rc2"
            )
            == set()
        )
        assert "head=" not in calls[0]["path"]

    def test_closed_heads_raises_so_the_caller_can_refuse_to_reclaim(self, monkeypatch):
        self._patch_api(monkeypatch, status=401, payload={"message": "Bad credentials"})

        with pytest.raises(GitHubRestError) as excinfo:
            _GitHubClient(token="t").closed_pull_request_heads(
                repo="owner/catalog", branch="review/rc2"
            )

        assert "owner/catalog" in str(excinfo.value)
        assert "Bad credentials" in str(excinfo.value)


class TestClosedPullRequestHeadLookup:
    """A failed lookup contributes no proof; it never fabricates a head."""

    def test_an_unreachable_api_yields_no_heads_instead_of_raising(self, monkeypatch):
        class Refusing:
            def closed_pull_request_heads(self, *, repo, branch, head_owner=None):
                raise GitHubRestError("HTTP 500 Server Error")

        monkeypatch.setattr(
            "iter_codex.standard_names.catalog_release._github_slug",
            lambda _path, remote: ("fork", "catalog"),
        )

        assert (
            _closed_pr_heads(
                Path("/nonexistent"), "review/rc2", github_client=Refusing()
            )
            == set()
        )

    def test_both_catalog_remotes_are_queried_with_the_fork_as_head_owner(
        self, monkeypatch
    ):
        seen: list[tuple[str, str | None]] = []

        class Recording:
            def closed_pull_request_heads(self, *, repo, branch, head_owner=None):
                seen.append((repo, head_owner))
                return {"c" * 40} if repo == "upstream/catalog" else set()

        slugs = {"origin": ("fork", "catalog"), "upstream": ("upstream", "catalog")}
        monkeypatch.setattr(
            "iter_codex.standard_names.catalog_release._github_slug",
            lambda _path, remote: slugs[remote],
        )

        heads = _closed_pr_heads(
            Path("/nonexistent"), "review/rc2", github_client=Recording()
        )

        assert heads == {"c" * 40}
        assert sorted(seen) == [
            ("fork/catalog", "fork"),
            ("upstream/catalog", "fork"),
        ]


class TestOnePullRequestTransport:
    """The catalog's pull-request client and the registry share one transport.

    Two urllib request builders existed side by side, one here and one in the
    registry module. A second builder is a second place for a header, a
    timeout or a token-resolution rule to drift, so the seam is now a single
    function both import.
    """

    def test_catalog_client_calls_the_shared_transport(self):
        from iter_codex.graph import ghcr
        from iter_codex.standard_names import catalog_release

        assert catalog_release._github_api is ghcr.github_api_call
        assert catalog_release.GitHubRestError is ghcr.GitHubRestError

    def test_the_shared_transport_is_the_only_urllib_request_builder(self):
        import inspect

        from iter_codex.graph import ghcr
        from iter_codex.standard_names import catalog_release

        for module in (ghcr, catalog_release):
            source = inspect.getsource(module)
            builders = source.count("urllib.request.Request(")
            expected = 1 if module is ghcr else 0
            assert builders == expected, (
                f"{module.__name__} builds {builders} GitHub requests directly"
            )

    def test_a_json_body_travels_as_a_json_document(self, monkeypatch):
        sent: dict = {}

        class _Response:
            status = 201
            headers: dict = {}

            def read(self):
                return b'{"number": 5}'

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        def fake_urlopen(request, timeout=None):
            sent["url"] = request.full_url
            sent["method"] = request.get_method()
            sent["data"] = request.data
            sent["content_type"] = request.get_header("Content-type")
            return _Response()

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

        from iter_codex.graph.ghcr import github_api_call

        status, body = github_api_call(
            "POST", "/repos/o/r/pulls", payload={"title": "t"}, token="tok"
        )

        assert (status, body) == (201, {"number": 5})
        assert sent["method"] == "POST"
        assert sent["url"] == "https://api.github.com/repos/o/r/pulls"
        assert json.loads(sent["data"]) == {"title": "t"}
        assert sent["content_type"] == "application/json"
