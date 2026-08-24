"""Security test: VULN-005/VULN-006 — verify must not accept a substituted report.

CWE-345. The ``vulnhunt-results-dir`` / ``vulnhunt-finding-id`` /
``vulnfix-key`` markers come from the issue body, which anyone able to
comment on the issue can author or edit. ``stage_report`` therefore makes
the downloaded report vouch for the issues under verification via its
producer-written ``scan_manifest.json`` before the report reaches the
verifier.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import pytest

from agent import verify_resolve
from agent.config import AgentConfig, VerifyConfig
from agent.verify_resolve import (
    ReportBinding,
    ReportBindingError,
    stage_report,
    verify_report_binding,
)


SCAN_ID = "victim_VULNHUNT_RESULTS_2026-07-12-191114"
OTHER_SCAN_ID = "victim_VULNHUNT_RESULTS_2026-01-01-000000"
KEY = "0123456789abcdef"


def _manifest(
    *,
    scan_id: str = SCAN_ID,
    finding_id: str = "VULN-001",
    vulnfix_key: str = KEY,
    issue_url: str = "https://github.com/acme/victim/issues/42",
) -> dict[str, Any]:
    return {
        "schema_version": "1",
        "scan_id": scan_id,
        "agent_exit_code": 0,
        "cost_usd": 0.0,
        "findings": [{"id": finding_id, "vulnfix_key": vulnfix_key}],
        "posted": [
            {"finding_id": finding_id, "title": "t", "url": issue_url}
        ],
        "skipped": [],
        "failed": [],
    }


def _report(tmp_path: Path, manifest: dict[str, Any] | None, name: str = SCAN_ID) -> Path:
    report = tmp_path / name
    report.mkdir(parents=True, exist_ok=True)
    (report / "README.md").write_text("# report\n", encoding="utf-8")
    if manifest is not None:
        (report / "scan_manifest.json").write_text(
            json.dumps(manifest), encoding="utf-8"
        )
    return report


def _binding(**overrides: Any) -> ReportBinding:
    kwargs: dict[str, Any] = {
        "owner": "acme",
        "repo": "victim",
        "number": 42,
        "finding_id": "VULN-001",
        "vulnfix_key": KEY,
    }
    kwargs.update(overrides)
    return ReportBinding(**kwargs)


def test_matching_report_binds(tmp_path: Path) -> None:
    report = _report(tmp_path, _manifest())
    verify_report_binding(report, SCAN_ID, [_binding()])


def test_dedup_skipped_record_binds(tmp_path: Path) -> None:
    manifest = _manifest()
    manifest["posted"] = []
    manifest["skipped"] = [
        {"finding_id": "VULN-001", "matched_issue_numbers": [42], "via": "key"}
    ]
    report = _report(tmp_path, manifest)
    verify_report_binding(report, SCAN_ID, [_binding()])


# The exploit: the attacker edits the results-dir marker to name an
# unrelated published report whose verdict suits them. That report's
# manifest never names the issue under review.
def test_substituted_report_is_rejected(tmp_path: Path) -> None:
    report = _report(
        tmp_path,
        _manifest(
            scan_id=OTHER_SCAN_ID,
            issue_url="https://github.com/acme/other/issues/7",
        ),
        name=OTHER_SCAN_ID,
    )
    with pytest.raises(ReportBindingError):
        verify_report_binding(report, OTHER_SCAN_ID, [_binding()])


def test_report_naming_a_different_issue_is_rejected(tmp_path: Path) -> None:
    report = _report(
        tmp_path,
        _manifest(issue_url="https://github.com/acme/victim/issues/999"),
    )
    with pytest.raises(ReportBindingError):
        verify_report_binding(report, SCAN_ID, [_binding()])


def test_report_for_a_different_repo_is_rejected(tmp_path: Path) -> None:
    report = _report(
        tmp_path,
        _manifest(issue_url="https://github.com/acme/decoy/issues/42"),
    )
    with pytest.raises(ReportBindingError):
        verify_report_binding(report, SCAN_ID, [_binding()])


def test_finding_id_absent_from_report_is_rejected(tmp_path: Path) -> None:
    report = _report(tmp_path, _manifest())
    with pytest.raises(ReportBindingError):
        verify_report_binding(report, SCAN_ID, [_binding(finding_id="VULN-002")])


def test_forged_vulnfix_key_is_rejected(tmp_path: Path) -> None:
    report = _report(tmp_path, _manifest())
    with pytest.raises(ReportBindingError):
        verify_report_binding(
            report, SCAN_ID, [_binding(vulnfix_key="ffffffffffffffff")]
        )


def test_scan_id_mismatch_is_rejected(tmp_path: Path) -> None:
    report = _report(tmp_path, _manifest(scan_id=OTHER_SCAN_ID))
    with pytest.raises(ReportBindingError):
        verify_report_binding(report, SCAN_ID, [_binding()])


def test_missing_manifest_is_rejected(tmp_path: Path) -> None:
    report = _report(tmp_path, None)
    with pytest.raises(ReportBindingError):
        verify_report_binding(report, SCAN_ID, [_binding()])


def test_every_issue_must_bind(tmp_path: Path) -> None:
    report = _report(tmp_path, _manifest())
    with pytest.raises(ReportBindingError):
        verify_report_binding(
            report, SCAN_ID, [_binding(), _binding(number=43)]
        )


# ---------- stage_report enforcement ----------------------------------------


def _config(
    agent_config: Callable[..., AgentConfig], *, require: bool = True
) -> AgentConfig:
    return agent_config(
        verify=VerifyConfig(
            scratch_base_dir="./verify_runs",
            clone_timeout_seconds=300,
            repo_aliases={},
            require_report_binding=require,
        )
    )


def _patch_download(monkeypatch: pytest.MonkeyPatch, source: Path) -> None:
    """Stand in for the network fetch: hand stage_report a local report."""

    class _Downloaded:
        path = source

        def cleanup(self) -> None:
            return None

    monkeypatch.setattr(
        verify_resolve,
        "download_named_report",
        lambda *a, **k: _Downloaded(),
    )


def test_stage_report_rejects_substituted_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_config: Callable[..., AgentConfig],
) -> None:
    source = _report(
        tmp_path / "remote",
        _manifest(
            scan_id=OTHER_SCAN_ID,
            issue_url="https://github.com/acme/other/issues/7",
        ),
        name=OTHER_SCAN_ID,
    )
    _patch_download(monkeypatch, source)
    destination = tmp_path / "run" / "report"
    with pytest.raises(ReportBindingError):
        stage_report(
            "https://github.com/acme/victim.git",
            OTHER_SCAN_ID,
            destination,
            config=_config(agent_config),
            bindings=[_binding()],
        )
    # The rejected report must not be left behind for the verifier.
    assert not (destination / OTHER_SCAN_ID).exists()


def test_stage_report_accepts_bound_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_config: Callable[..., AgentConfig],
) -> None:
    source = _report(tmp_path / "remote", _manifest())
    _patch_download(monkeypatch, source)
    staged = stage_report(
        "https://github.com/acme/victim.git",
        SCAN_ID,
        tmp_path / "run" / "report",
        config=_config(agent_config),
        bindings=[_binding()],
    )
    assert (staged / "README.md").is_file()


def test_stage_report_opt_out_downgrades_to_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_config: Callable[..., AgentConfig],
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _report(tmp_path / "remote", None)
    _patch_download(monkeypatch, source)
    with caplog.at_level("WARNING"):
        staged = stage_report(
            "https://github.com/acme/victim.git",
            SCAN_ID,
            tmp_path / "run" / "report",
            config=_config(agent_config, require=False),
            bindings=[_binding()],
        )
    assert staged.is_dir()
    assert "advisory" in caplog.text
