"""Resolve verify-mode inputs that require git / GitHub operations.

Two responsibilities:

1. **repo_hint → git URL.** The pre-flight cross-repo extractor
   (``agent/verify_refs.py``) emits free-form ``repo_hint`` strings
   (e.g. ``../platform-validators``,
   ``github.cloud.example/shared/foo``). The agent **never infers**
   URLs by org guessing or path matching: resolution succeeds only
   when the hint is already a URL or maps exactly to an alias in
   ``verify.repo_aliases``. Anything else resolves to ``None`` and
   the caller records the hint as unresolvable (per design §8.3).

2. **Named-report download + target clone.** Thin wrappers around
   ``download_named_report`` (specific scan results dir) and
   ``clone_at_commit`` (commit-pinned target repo), used by the
   orchestrator to stage the kickoff inputs.

Failures raise ``ResolveError`` so the orchestrator can map them to
exit code 1 without parsing exception messages.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .clone import clone_at_commit, shallow_clone
from .config import AgentConfig, GitHubConfig, PublishConfig, VerifyConfig
from .issues_remote_report import DownloadedReport, download_named_report

logger = logging.getLogger(__name__)


class ResolveError(RuntimeError):
    """Verify-side resolve operation (clone/download) failed."""


class ReportBindingError(ResolveError):
    """The downloaded report is not the one the verified issues came from."""


# Producer-side manifest written by ``agent/manifest.py`` into every
# results directory (``scan_manifest.schema.json``). It is published
# with the report, so it lives in the reports repo — outside the reach
# of whoever authored the issue body.
_MANIFEST_FILENAME = "scan_manifest.json"

# ``https://<host>/<owner>/<repo>/issues/<number>`` — the shape the
# manifest schema enforces for ``posted_record.url``.
_ISSUE_URL_RE = re.compile(
    r"^https://[^/]+/([^/]+)/([^/]+)/issues/(\d+)$", re.IGNORECASE
)


@dataclass(frozen=True)
class ReportBinding:
    """One issue under verification, as identified by its own markers.

    ``finding_id`` / ``vulnfix_key`` come from the (reconstructed) issue
    body; ``owner`` / ``repo`` / ``number`` come from the operator-supplied
    issue URL. Only the latter three are trustworthy, which is exactly why
    the report has to vouch for the former two — see
    ``verify_report_binding``.
    """

    owner: str
    repo: str
    number: int
    finding_id: str
    vulnfix_key: str


def _load_manifest(report_dir: Path, results_dir_name: str) -> dict:
    manifest_path = report_dir / _MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ReportBindingError(
            f"Report {results_dir_name!r} has no {_MANIFEST_FILENAME}; cannot "
            "bind it to the issues under verification. Reports published "
            "before the manifest existed can only be verified with "
            "verify.require_report_binding = false."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReportBindingError(
            f"Could not read {_MANIFEST_FILENAME} in report "
            f"{results_dir_name!r}: {exc}"
        ) from exc
    if not isinstance(manifest, dict):
        raise ReportBindingError(
            f"{_MANIFEST_FILENAME} in report {results_dir_name!r} is not a "
            "JSON object."
        )
    scan_id = str(manifest.get("scan_id") or "")
    if scan_id != results_dir_name:
        raise ReportBindingError(
            f"{_MANIFEST_FILENAME} declares scan_id {scan_id!r} but the "
            f"downloaded directory is {results_dir_name!r}."
        )
    return manifest


def _manifest_records(manifest: dict, key: str) -> list[dict]:
    raw = manifest.get(key)
    if not isinstance(raw, list):
        return []
    return [r for r in raw if isinstance(r, dict)]


def _issue_is_recorded(manifest: dict, binding: ReportBinding) -> bool:
    """True when the manifest says this scan owns this issue number.

    Two producer paths put a finding on an issue: ``posted`` (the scan
    created the issue, recording its URL) and ``skipped`` (dedup matched
    an issue an earlier scan created, recording its number).
    """
    for record in _manifest_records(manifest, "posted"):
        if str(record.get("finding_id") or "") != binding.finding_id:
            continue
        m = _ISSUE_URL_RE.match(str(record.get("url") or ""))
        if not m:
            continue
        owner, repo, number = m.group(1), m.group(2), int(m.group(3))
        if (
            owner.lower() == binding.owner.lower()
            and repo.lower() == binding.repo.lower()
            and number == binding.number
        ):
            return True
    for record in _manifest_records(manifest, "skipped"):
        if str(record.get("finding_id") or "") != binding.finding_id:
            continue
        numbers = record.get("matched_issue_numbers")
        if isinstance(numbers, list) and binding.number in [
            n for n in numbers if isinstance(n, int)
        ]:
            return True
    return False


def verify_report_binding(
    report_dir: Path,
    results_dir_name: str,
    bindings: Sequence[ReportBinding],
) -> None:
    """Check the staged report actually produced the issues being verified.

    The report name and the finding markers reach us through the issue
    body, which anyone able to comment on the issue can author or edit
    (CWE-345). Rather than trusting them, we make the report — fetched
    from the operator's publish destination, which the issue author
    cannot write — vouch for each issue:

    * ``scan_manifest.json`` exists and its ``scan_id`` is the directory
      we downloaded;
    * the manifest lists the marker's ``VULN-NNN`` with the marker's
      ``vulnfix_key`` (so the finding identity is the report's, not the
      issue author's);
    * the manifest records that very issue for that finding, either as
      ``posted`` (URL owner/repo/number match) or as a dedup ``skipped``
      match on the issue number.

    A substituted report fails the last check: an unrelated scan's
    manifest never names the issue under review.

    Raises ``ReportBindingError`` (a ``ResolveError``) on the first
    failure so the orchestrator aborts before the report reaches the
    verifier.
    """
    if not bindings:
        raise ReportBindingError(
            f"Refusing to stage report {results_dir_name!r} with no issue to "
            "bind it to."
        )
    manifest = _load_manifest(report_dir, results_dir_name)
    findings = {
        str(f.get("id") or ""): f for f in _manifest_records(manifest, "findings")
    }
    for binding in bindings:
        finding = findings.get(binding.finding_id)
        if finding is None:
            raise ReportBindingError(
                f"Issue #{binding.number} claims finding {binding.finding_id}, "
                f"but report {results_dir_name!r} does not contain it."
            )
        expected_key = str(finding.get("vulnfix_key") or "").lower()
        if expected_key != binding.vulnfix_key.lower():
            raise ReportBindingError(
                f"Issue #{binding.number} carries vulnfix-key "
                f"{binding.vulnfix_key!r} for {binding.finding_id}, but report "
                f"{results_dir_name!r} records {expected_key!r}."
            )
        if not _issue_is_recorded(manifest, binding):
            raise ReportBindingError(
                f"Report {results_dir_name!r} does not record issue "
                f"#{binding.number} on {binding.owner}/{binding.repo} for "
                f"{binding.finding_id}; the issue's vulnhunt-results-dir "
                "marker names a report it did not come from."
            )


# Pattern matching a likely git URL (HTTPS or SSH). We only care about
# whether the hint *looks like* a URL — actual cloneability is decided
# by git when we attempt to clone.
_URL_LIKE_RE = re.compile(r"^(https?://|git@[^:]+:|ssh://)")


def _hint_host(url: str) -> str | None:
    """Extract the lowercased hostname from a URL-shaped hint, else None.

    Handles the three shapes ``_URL_LIKE_RE`` accepts: ``https?://`` and
    ``ssh://`` (parsed by ``urlparse``) and the scp-like ``git@host:path``
    form (parsed by hand — ``urlparse`` does not understand it).
    """
    if url.startswith("git@"):
        host = url[len("git@"):].split(":", 1)[0]
        return host.lower() or None
    parsed = urlparse(url)
    return parsed.hostname.lower() if parsed.hostname else None


def resolve_repo_hint(
    hint: str,
    aliases: dict[str, str],
    *,
    allowed_hosts: Iterable[str] = (),
) -> str | None:
    """Map a verify-skill ``repo_hint`` to a clonable git URL.

    Strategies (first match wins, no inference fallback):

    1. ``hint`` already looks like a URL (matches ``_URL_LIKE_RE``) AND
       its host is in ``allowed_hosts`` (case-insensitive) → return it
       as-is. A URL-shaped hint whose host is not allow-listed resolves
       to ``None`` — this is the SSRF guard (CWE-918): attacker-authored
       comments cannot steer the clone at an arbitrary or internal host.
    2. ``hint`` matches an exact key in operator-authored ``aliases`` →
       return the mapped URL. Aliases are config, so they are trusted
       regardless of host.

    Returns ``None`` when neither strategy applies — the caller treats
    the hint as unresolvable and annotates the comments file with an
    R6 entry (see ``verify_extract.render_comments_file``).
    """
    cleaned = (hint or "").strip()
    if not cleaned:
        return None
    if _URL_LIKE_RE.match(cleaned):
        allowed = {h.lower() for h in allowed_hosts if h}
        host = _hint_host(cleaned)
        if host is not None and host in allowed:
            return cleaned
        logger.warning(
            "Repo hint is a URL on a non-allow-listed host (%r); refusing "
            "to resolve it as a clone target.",
            host,
        )
        return None
    return aliases.get(cleaned)


def authorized_token_path_prefixes(
    aliases: dict[str, str], extra: Iterable[str] = ()
) -> tuple[str, ...]:
    """Compute the owner/repo path prefixes eligible for operator-token
    attachment on additional-repo clones (confused-deputy guard, CWE-441).

    Primary source: the owner segment of each operator-authored
    ``repo_aliases`` URL (aliases are trusted config). Extended by any
    explicit ``extra`` prefixes (``config.verify.token_path_prefixes``).
    """
    prefixes: set[str] = {p.strip() for p in extra if p and p.strip()}
    for url in aliases.values():
        if url.startswith("git@"):
            path = url[len("git@"):].split(":", 1)[1] if ":" in url else ""
        else:
            path = urlparse(url).path
        owner = path.strip("/").split("/")[0] if path.strip("/") else ""
        if owner:
            prefixes.add(owner)
    return tuple(sorted(prefixes))


def clone_additional_repo(
    url: str,
    base_dir: Path,
    *,
    github_token: str,
    github_host: str,
    timeout_seconds: int,
    allowed_token_path_prefixes: Iterable[str] = (),
) -> Path:
    """Shallow-clone a resolved additional-repo URL into ``base_dir``.

    Raises ``ResolveError`` on clone failure; the caller will record
    the hint as unresolvable in that case (the URL existed but
    wasn't reachable / authorized).

    ``allowed_token_path_prefixes`` scopes operator-token attachment to
    authorized owner / owner-repo paths (confused-deputy guard, CWE-441).
    Additional repos come from attacker-influenceable comment hints, so
    the token is attached only for operator-authorized paths; an empty
    tuple (the default) attaches no token at all.
    """
    base_dir.mkdir(parents=True, exist_ok=True)
    try:
        return shallow_clone(
            url,
            base_dir,
            timeout_seconds=timeout_seconds,
            github_token=github_token,
            github_host=github_host,
            allowed_token_path_prefixes=allowed_token_path_prefixes,
        )
    except RuntimeError as exc:
        raise ResolveError(
            f"Could not clone additional repo {url!r}: {exc}"
        ) from exc


def clone_target_repo(
    repo_url: str,
    target_dir: Path,
    *,
    commit: str | None,
    github_token: str,
    github_host: str,
    timeout_seconds: int,
) -> Path:
    """Clone the target repo (HEAD or commit-pinned) into ``target_dir``.

    When ``commit`` is supplied, uses ``clone_at_commit`` for strict
    SHA pinning. Otherwise falls back to a vanilla shallow clone of
    the default branch.
    """
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        if commit:
            return clone_at_commit(
                repo_url,
                target_dir,
                commit,
                timeout_seconds=timeout_seconds,
                github_token=github_token,
                github_host=github_host,
            )
        return shallow_clone(
            repo_url,
            target_dir,
            timeout_seconds=timeout_seconds,
            github_token=github_token,
            github_host=github_host,
        )
    except RuntimeError as exc:
        raise ResolveError(
            f"Could not clone target repo {repo_url!r}: {exc}"
        ) from exc


def stage_report(
    source_repo_url: str,
    results_dir_name: str,
    destination_dir: Path,
    *,
    config: AgentConfig,
    bindings: Sequence[ReportBinding],
) -> Path:
    """Download the named scan results and materialize them at ``destination_dir``.

    ``download_named_report`` fetches into a ``tempfile.mkdtemp`` it
    owns; we copy the matched directory into ``destination_dir`` so
    the agent's scratch tree contains every input under a single
    parent (``<run-id>/repo``, ``<run-id>/report``, ...). The tempdir
    is cleaned up before returning.

    Returns the local path to the staged report.

    Security / trust boundary (VULN-005, VULN-006 — CWE-345):
        ``results_dir_name`` and the companion ``vulnfix-key`` /
        ``vulnhunt-finding-id`` markers originate from the issue body, which
        can be attacker-authored: without a binding, an actor who controls
        the markers can point verify at an unrelated published report and
        skew the LLM verdict. ``bindings`` closes that path — the staged
        report's producer-written ``scan_manifest.json`` (published to the
        operator's reports repo, which the issue author cannot write) must
        name each issue under verification and agree with its finding
        markers, or the report is rejected before it reaches the verifier
        (``verify_report_binding``). Operators verifying pre-manifest legacy
        reports can downgrade the check to a warning with
        ``verify.require_report_binding = false``; the verdict is advisory
        then. Path traversal via ``results_dir_name`` is blocked at
        extraction (VULN-004, ``verify_extract._RE_RESULTS_DIR``).
    """
    destination_dir.mkdir(parents=True, exist_ok=True)
    try:
        downloaded: DownloadedReport = download_named_report(
            source_repo_url,
            results_dir_name,
            config=config,
            timeout_seconds=config.verify.clone_timeout_seconds,
        )
    except Exception as exc:
        raise ResolveError(
            f"Could not download named report {results_dir_name!r} for "
            f"{source_repo_url!r}: {exc}"
        ) from exc
    try:
        # Copy contents into destination_dir/<results_dir_name>/.
        target = destination_dir / results_dir_name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(downloaded.path, target)
    finally:
        downloaded.cleanup()

    try:
        verify_report_binding(target, results_dir_name, bindings)
    except ReportBindingError as exc:
        if config.verify.require_report_binding:
            shutil.rmtree(target, ignore_errors=True)
            raise
        logger.warning(
            "Report binding check failed (%s); continuing because "
            "verify.require_report_binding is false — this verdict is "
            "advisory only.",
            exc,
        )
    return target
