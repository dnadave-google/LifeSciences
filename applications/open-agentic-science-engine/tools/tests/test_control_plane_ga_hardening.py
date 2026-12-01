# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""GA control-plane hardening tests (#347, #348, #349, #350, #351, #352, #354).

Covers real unit, concurrency, OS-isolation, and negative/adversarial tests:
  - #347: flock-locked atomic write_record, append_event, and monotonic next_id
  - #349: OS-level Phase-2 network isolation via unshare (-rn / --net) + strict fail-closed
  - #348: ROLE_AUTHORITY enforcement on transition_workorder and validate_2 guard on accept-all
  - #351/#352: cite.py claimed_title extraction/preservation, refusal to auto-verify
    when claimed_title is None, and manifest schema alignment
  - #350/#352: validate.py .oase/program.yaml version_policy (no stub PASS),
    zero-tag source_tags_resolve (no vacuous PASS), cross-tool and null work_order_id rejection
  - #354: triage.py deterministic ranking and top-K shortlist cutoff
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest.mock as mock
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

TOOLS_DIR = Path(__file__).resolve().parent.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from oase.commands.cite import (  # noqa: E402
    _extract_citations,
    _resolve_citation,
    cite as cite_group,
)
from oase.commands.validate import (  # noqa: E402
    _check_deliverables_exist,
    _check_source_tags_resolve,
    _check_version_policy,
    verify_tool_output_exists,
)
from oase.commands.workorder import (  # noqa: E402
    ROLE_AUTHORITY,
    _try_accept_single,
    transition_workorder,
    workorder as workorder_group,
)
from oase.common import AppState  # noqa: E402
from oase.core import controlstore, http, netns  # noqa: E402
from oase.core.env import CLI_VERSION  # noqa: E402
from oase.core.errors import PhaseContractError, Refusal  # noqa: E402
from oase.core.triage import (  # noqa: E402
    ConceptTriageResult,
    WorkstreamResult,
    rank_concepts,
)

_NOW = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _make_project(tmp_path: Path) -> Path:
    project = tmp_path / "project"
    (project / ".oase").mkdir(parents=True)
    controlstore.ensure_control_dirs(project)
    return project


def _make_wo(wo_id: str = "WO-001", state: str = "committed", **overrides: Any) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "id": wo_id,
        "revision": 1,
        "state": state,
        "decision_question": "Does candidate target X show selective dependency?",
        "requested_role": "computational-biologist",
        "stage": "stage1",
        "cycle": "C1",
        "context": {"content": "context", "artifact_links": []},
        "dependencies": [],
        "capabilities": ["genomics"],
        "deliverables": {"layer_0_classes": ["genomics"], "layer_1": []},
        "acceptance_criteria": {"criteria": "pass"},
        "alert_policy": {"notify": "lead"},
        "priority": "normal",
        "resource_class": "standard",
        "report_to": "science-program-lead",
        "created_at": _NOW,
        "committed_at": _NOW,
    }
    rec.update(overrides)
    return rec


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ===========================================================================
# 1. #347 — Atomic locked controlstore I/O
# ===========================================================================


def test_347_concurrent_next_id_no_duplicates(tmp_path: Path) -> None:
    """Concurrent next_id calls allocate strictly unique sequential IDs."""
    project = _make_project(tmp_path)

    def _alloc(_i: int) -> str:
        return controlstore.next_id(project, "work-order")

    with ThreadPoolExecutor(max_workers=12) as pool:
        wo_ids = list(pool.map(_alloc, range(24)))

    assert len(wo_ids) == 24
    assert len(set(wo_ids)) == 24, f"Duplicate WO IDs allocated: {wo_ids}"
    assert sorted(wo_ids) == [f"WO-{i:03d}" for i in range(1, 25)]

    with ThreadPoolExecutor(max_workers=8) as pool:
        dr_ids = list(pool.map(lambda _: controlstore.next_id(project, "decision"), range(16)))
    assert len(set(dr_ids)) == 16
    assert sorted(dr_ids) == [f"DR-{i:03d}" for i in range(1, 17)]


def test_347_concurrent_write_record_no_torn_json(tmp_path: Path) -> None:
    """Concurrent write_record calls produce valid atomic JSON on every read."""
    project = _make_project(tmp_path)
    wo_path = controlstore.write_record(project, "work-order", "WO-001-r1", _make_wo())

    def _writer(idx: int) -> None:
        rec = _make_wo(decision_question=f"Concurrent update {idx} " + ("x" * 2048))
        controlstore.write_record(project, "work-order", "WO-001-r1", rec)

    def _reader(_idx: int) -> dict[str, Any]:
        return json.loads(wo_path.read_text(encoding="utf-8"))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = []
        for i in range(20):
            futs.append(pool.submit(_writer, i))
            futs.append(pool.submit(_reader, i))
        for fut in futs:
            fut.result()

    # No leftover .tmp files in work-orders directory
    leftovers = list((project / controlstore.CONTROL_DIR / "work-orders").glob("*.tmp"))
    assert leftovers == []


def test_347_concurrent_append_event_valid_ndjson(tmp_path: Path) -> None:
    """Concurrent append_event calls never interleave partial NDJSON lines."""
    project = _make_project(tmp_path)

    def _append(i: int) -> None:
        controlstore.append_event(
            project,
            {
                "type": "workorder.transition",
                "subject_id": f"WO-{i:03d}",
                "revision": 1,
                "from_state": "proposed",
                "to_state": "committed",
                "actor": "controller",
                "detail": {"payload": "y" * 512, "index": i},
            },
        )

    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(_append, range(40)))

    events_file = project / controlstore.CONTROL_DIR / "events.ndjson"
    lines = [ln for ln in events_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 40
    parsed = [json.loads(ln) for ln in lines]
    assert {e["detail"]["index"] for e in parsed} == set(range(40))


def test_347_append_event_refuses_symlink(tmp_path: Path) -> None:
    """append_event fails closed when events.ndjson is a symlink."""
    project = _make_project(tmp_path)
    outside = tmp_path / "outside.log"
    outside.write_text("", encoding="utf-8")
    events_path = project / controlstore.CONTROL_DIR / "events.ndjson"
    events_path.unlink()
    events_path.symlink_to(outside)

    with pytest.raises(Refusal, match="symlink"):
        controlstore.append_event(project, {"type": "test"})


# ===========================================================================
# 2. #349 — OS-level Phase-2 network namespace isolation
# ===========================================================================


def test_349_strict_mode_fails_closed_when_unshare_missing() -> None:
    """Strict mode MUST fail closed with NetnsUnavailableError, never silently fall back."""
    with pytest.raises(netns.NetnsUnavailableError) as exc_info:
        netns.wrap_command(["echo", "hi"], strict=True, unshare_bin="/nonexistent/unshare")
    assert isinstance(exc_info.value, PhaseContractError)

    with pytest.raises(netns.NetnsUnavailableError):
        netns.run_isolated(["echo", "hi"], strict=True, unshare_bin="/nonexistent/unshare")


def test_349_non_strict_allows_explicit_opt_out() -> None:
    """Non-strict mode returns unwrapped command only when strict=False is explicit."""
    wrapped = netns.wrap_command(["echo", "hi"], strict=False, unshare_bin="/nonexistent/unshare")
    assert wrapped == ["echo", "hi"]


def test_349_http_enforce_phase_two_strict_fails_closed() -> None:
    """http.enforce_phase_two with strict_netns=True fails closed when unshare is unavailable."""
    try:
        with pytest.raises(netns.NetnsUnavailableError):
            http.enforce_phase_two(
                "unit test phase 2",
                strict_netns=True,
                unshare_bin="/nonexistent/unshare",
            )
    finally:
        http._network_forbidden = None
        netns.reset_phase_two_isolation()


def test_349_live_unshare_blocks_outbound_network() -> None:
    """When unshare is available on Linux, isolated subprocess cannot reach external network."""
    probe = netns.probe_netns()
    if not probe.available:
        pytest.skip(f"unshare netns unavailable in this environment: {probe.detail}")

    # Local compute succeeds inside the isolated netns
    ok_proc = netns.run_isolated(
        [sys.executable, "-c", "print(2 + 2)"],
        strict=True,
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0
    assert ok_proc.stdout.strip() == "4"

    # Outbound TCP socket connect MUST fail inside the isolated netns
    net_probe = netns.run_isolated(
        [
            sys.executable,
            "-c",
            (
                "import socket, sys\n"
                "s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
                "s.settimeout(2)\n"
                "try:\n"
                "    s.connect(('1.1.1.1', 443))\n"
                "    sys.exit(0)\n"
                "except OSError as e:\n"
                "    print(f'BLOCKED:{e.errno}')\n"
                "    sys.exit(42)\n"
            ),
        ],
        strict=True,
        capture_output=True,
        text=True,
    )
    assert net_probe.returncode == 42, f"Expected network blocked, got rc={net_probe.returncode}"
    assert "BLOCKED:" in net_probe.stdout

    # Verify wiring with http.enforce_phase_two + run_phase_two_subprocess
    try:
        http.enforce_phase_two("test phase-2 isolation", strict_netns=True)
        assert http.network_forbidden() is not None
        assert netns.phase_two_active() is not None
        p2 = netns.run_phase_two_subprocess(
            [sys.executable, "-c", "import socket; socket.create_connection(('1.1.1.1', 443), timeout=1)"],
            strict=True,
            capture_output=True,
            text=True,
        )
        assert p2.returncode != 0
    finally:
        http._network_forbidden = None
        netns.reset_phase_two_isolation()


# ===========================================================================
# 3. #348 — ROLE_AUTHORITY & accept-all validate_2 guard
# ===========================================================================


def test_348_role_authority_blocks_unauthorized_transitions(tmp_path: Path) -> None:
    """Unauthorized roles (or missing role) fail closed on transition_workorder."""
    project = _make_project(tmp_path)
    controlstore.write_record(
        project,
        "work-order",
        "WO-001-r1",
        _make_wo("WO-001", state="mechanically_validated"),
    )

    assert "specialist" not in ROLE_AUTHORITY["scientifically_accepted"]
    assert "controller" not in ROLE_AUTHORITY["scientifically_accepted"]

    for bad_role in (None, "", "specialist", "controller", "unknown-agent"):
        with pytest.raises(Refusal, match="unauthorized role"):
            transition_workorder(
                project,
                "WO-001",
                "scientifically_accepted",
                caller_role=bad_role,
            )

    # State must remain unchanged after failed attempts
    rec = controlstore.read_record(project, "work-order", "WO-001-r1")
    assert rec["state"] == "mechanically_validated"

    # Authorized role succeeds and records actor in event log
    updated, old_s, new_s = transition_workorder(
        project,
        "WO-001",
        "scientifically_accepted",
        caller_role="scientific-reviewer",
    )
    assert (old_s, new_s) == ("mechanically_validated", "scientifically_accepted")
    assert updated["state"] == "scientifically_accepted"

    events = [
        json.loads(ln)
        for ln in (project / controlstore.CONTROL_DIR / "events.ndjson")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    assert events[-1]["actor"] == "scientific-reviewer"


def test_348_cli_transition_requires_role_for_scientific_acceptance(tmp_path: Path) -> None:
    """CLI `oase workorder transition WO-001 scientifically_accepted` enforces --role."""
    project = _make_project(tmp_path)
    controlstore.write_record(
        project,
        "work-order",
        "WO-001-r1",
        _make_wo("WO-001", state="mechanically_validated"),
    )
    runner = CliRunner(env={"OASE_PROJECT": str(project)})

    # Missing --role -> refused
    r_missing = runner.invoke(
        workorder_group,
        ["transition", "WO-001", "scientifically_accepted"],
        obj=AppState(project_override=str(project)),
    )
    assert r_missing.exit_code == 9
    assert "unauthorized role" in r_missing.output.lower()

    # Unauthorized --role specialist -> refused
    r_bad = runner.invoke(
        workorder_group,
        ["transition", "WO-001", "scientifically_accepted", "--role", "specialist"],
        obj=AppState(project_override=str(project)),
    )
    assert r_bad.exit_code == 9

    # Authorized --role science-program-lead -> succeeds
    r_ok = runner.invoke(
        workorder_group,
        ["transition", "WO-001", "scientifically_accepted", "--role", "science-program-lead"],
        obj=AppState(project_override=str(project)),
    )
    assert r_ok.exit_code == 0, r_ok.output


def test_348_accept_all_blocks_without_independent_validate2(tmp_path: Path) -> None:
    """accept-all refuses to promote to scientifically_accepted without valid independent validate_2."""
    project = _make_project(tmp_path)
    rec = _make_wo(
        "WO-001",
        state="mechanically_validated",
        requested_role="scientific-reviewer",
    )
    controlstore.write_record(project, "work-order", "WO-001-r1", rec)

    # 1. No validate_2 record -> blocked
    r1 = _try_accept_single(project, rec)
    assert r1["outcome"] == "pending_scientific_review"
    assert controlstore.read_record(project, "work-order", "WO-001-r1")["state"] == "mechanically_validated"

    # 2. Self-review validate_2 (reviewer_role == requested_role) -> blocked
    controlstore.write_record(
        project,
        "validation",
        "WO-001-r1-v2-self",
        {
            "work_order_id": "WO-001",
            "work_order_revision": 1,
            "run_id": None,
            "validated_at": _NOW,
            "result": "pass",
            "checks": [{"name": "reanalysis", "result": "pass"}],
            "phase": "validate_2",
            "reviewer_role": "scientific-reviewer",
        },
    )
    r2 = _try_accept_single(project, rec)
    assert r2["outcome"] == "pending_scientific_review"

    # 3. Independent validate_2 by science-program-lead -> accepted
    controlstore.write_record(
        project,
        "validation",
        "WO-001-r1-v2-indep",
        {
            "work_order_id": "WO-001",
            "work_order_revision": 1,
            "run_id": None,
            "validated_at": _NOW,
            "result": "pass",
            "checks": [{"name": "reanalysis", "result": "pass"}],
            "phase": "validate_2",
            "reviewer_role": "science-program-lead",
        },
    )
    r3 = _try_accept_single(project, rec)
    assert r3["outcome"] == "pass"
    assert controlstore.read_record(project, "work-order", "WO-001-r1")["state"] == "scientifically_accepted"


# ===========================================================================
# 4. #351 / #352 — Citation title concordance & manifest schema
# ===========================================================================


def test_352_cite_refuses_auto_verified_when_claimed_title_is_none() -> None:
    """Resolving an ID with claimed_title=None must emit unverified/title_unchecked, never verified."""
    mock_resp = mock.Mock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "resultList": {
            "result": [{"title": "Real Published Paper Title", "id": "25332249", "pmid": "25332249"}]
        }
    }
    with mock.patch("oase.core.http.request", return_value=mock_resp):
        res = _resolve_citation(
            {
                "raw_id": "PMID:25332249",
                "kind": "pmid",
                "normalised": "25332249",
                "claimed_title": None,
            },
            title_match_tolerance=0.8,
            title_suspect_floor=0.4,
        )

    assert res["status"] == "unverified"
    assert res["reason"] == "title_unchecked"
    assert res["title_match"] == "unspecified"
    assert res["resolved_title"] == "Real Published Paper Title"


def test_352_cite_extracts_claimed_title_from_structured_and_markdown(tmp_path: Path) -> None:
    """claimed_title is preserved from JSON claimed_title/title and extracted from Markdown links/quotes."""
    doc_json = tmp_path / "refs.json"
    doc_json.write_text(
        json.dumps(
            {
                "citations": [
                    {"pmid": "PMID:11111111", "claimed_title": "Explicit Claimed Title"},
                    {"doi": "10.1000/abc", "title": "Standard Title Field"},
                ]
            }
        ),
        encoding="utf-8",
    )
    cites_json, basis = _extract_citations(doc_json)
    assert basis == "structured"
    assert cites_json[0]["claimed_title"] == "Explicit Claimed Title"
    assert cites_json[1]["claimed_title"] == "Standard Title Field"

    doc_md = tmp_path / "notes.md"
    doc_md.write_text(
        'See [Palbociclib in Hormone-Receptor-Positive Breast Cancer](https://doi.org/10.1056/NEJMoa1505270).\n'
        'Also "Novel Kinase Inhibitor Mechanism" (PMID:25332249).\n'
        'Bare identifier without title: PMID:99999999.\n',
        encoding="utf-8",
    )
    cites_md, md_basis = _extract_citations(doc_md)
    assert md_basis == "regex-fallback"
    by_id = {c["normalised"]: c for c in cites_md}
    assert by_id["10.1056/NEJMoa1505270"]["claimed_title"] == "Palbociclib in Hormone-Receptor-Positive Breast Cancer"
    assert by_id["25332249"]["claimed_title"] == "Novel Kinase Inhibitor Mechanism"
    assert by_id["99999999"]["claimed_title"] is None


def test_352_cite_manifest_aligns_with_schema_and_blocks_all_verified_on_unchecked(
    tmp_path: Path,
) -> None:
    """verify_cmd emits target_id + title_match and sets all_verified=False when titles are unchecked."""
    project = _make_project(tmp_path)
    (project / "raw" / "literature").mkdir(parents=True, exist_ok=True)
    doc = project / "bare.md"
    doc.write_text("Reference PMID:25332249 without any title.\n", encoding="utf-8")

    mock_resp = mock.Mock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "resultList": {"result": [{"title": "Upstream Title", "id": "25332249", "pmid": "25332249"}]}
    }
    runner = CliRunner(env={"OASE_PROJECT": str(project)})
    with mock.patch("oase.core.http.request", return_value=mock_resp):
        result = runner.invoke(
            cite_group,
            ["verify", str(doc), "--json"],
            obj=AppState(project_override=str(project)),
        )
    assert result.exit_code == 0, result.output
    manifest_path = project / "raw" / "literature" / "bare.citations.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Schema-aligned required fields
    for key in ("target_id", "target_file", "verified_at", "verifier", "summary", "citations"):
        assert key in manifest, f"Missing schema key: {key}"
    assert manifest["summary"]["verified"] == 0
    assert manifest["summary"]["unverified"] == 1
    assert manifest["summary"]["all_verified"] is False
    assert manifest["citations"][0]["status"] == "unverified"
    assert manifest["citations"][0]["reason"] == "title_unchecked"
    assert manifest["citations"][0]["title_match"] == "unspecified"


# ===========================================================================
# 5. #350 / #352 / #354 — validate.py & triage.py hardening
# ===========================================================================


def test_350_version_policy_reads_dot_oase_program_yaml_and_enforces_real_constraints(
    tmp_path: Path,
) -> None:
    """_check_version_policy reads .oase/program.yaml and enforces real constraints (no stub PASS)."""
    project = _make_project(tmp_path)

    # 1. Present .oase/program.yaml with no version_policy -> not_evaluated (never stub PASS)
    prog_yaml = project / ".oase" / "program.yaml"
    prog_yaml.write_text("program_name: demo\n", encoding="utf-8")
    res_none = _check_version_policy(project)
    assert res_none["result"] == "not_evaluated"
    assert res_none["status"] == "not_evaluated"

    # 2. min_cli_version above current CLI_VERSION -> fail
    prog_yaml.write_text(
        "version_policy:\n  min_cli_version: '99.0.0'\n",
        encoding="utf-8",
    )
    res_fail = _check_version_policy(project)
    assert res_fail["result"] == "fail"
    assert any("min_cli_version" in v for v in res_fail["detail"]["violations"])

    # 3. min_cli_version satisfied by current CLI_VERSION -> pass
    prog_yaml.write_text(
        f"version_policy:\n  min_cli_version: '{CLI_VERSION}'\n",
        encoding="utf-8",
    )
    res_pass = _check_version_policy(project)
    assert res_pass["result"] == "pass"
    assert res_pass["detail"]["program_yaml"] == ".oase/program.yaml"


def test_350_source_tags_zero_tags_never_vacuous_pass(tmp_path: Path) -> None:
    """Zero {source:} tags returns fail when Layer 0 deliverables are declared, else not_evaluated."""
    project = _make_project(tmp_path)
    finding = project / "findings" / "report.md"
    finding.parent.mkdir(parents=True, exist_ok=True)
    finding.write_text("# Report\n\nQ9ZZZ9 Kd is 3 nM with zero source tags.\n", encoding="utf-8")

    # With Layer 0 deliverables declared -> fail closed
    res_req = _check_source_tags_resolve(
        project,
        {"layer_1": ["findings/report.md"], "layer_0_classes": ["genomics"]},
    )
    assert res_req["result"] == "fail"
    assert res_req["status"] == "fail"

    # Without Layer 0 deliverables -> explicit not_evaluated (not pass/ok)
    res_no_l0 = _check_source_tags_resolve(
        project,
        {"layer_1": ["findings/report.md"]},
    )
    assert res_no_l0["result"] == "not_evaluated"
    assert res_no_l0["status"] == "not_evaluated"


def test_352_verify_tool_output_exists_rejects_null_wo_and_cross_tool(tmp_path: Path) -> None:
    """verify_tool_output_exists rejects null work_order_id, untracked files, and wrong tool."""
    project = _make_project(tmp_path)
    genomics_dir = project / "raw" / "genomics"
    genomics_dir.mkdir(parents=True, exist_ok=True)

    # 1. Untracked file (no sidecar) -> must NOT satisfy WO-002
    art_untracked = b'{"gene": "KRAS"}'
    (genomics_dir / "untracked.json").write_bytes(art_untracked)
    matched_untracked, _ = verify_tool_output_exists(project, "genomics", wo_id="WO-002")
    assert matched_untracked is False

    # 2. Sidecar with work_order_id: null -> must NOT satisfy WO-002 by default
    art_null = b'{"gene": "EGFR"}'
    (genomics_dir / "null_wo.json").write_bytes(art_null)
    (genomics_dir / "null_wo.meta.json").write_text(
        json.dumps(
            {
                "tool": "gwas",
                "subcommand": "fetch",
                "work_order_id": None,
                "outputs": [{"path": "null_wo.json", "sha256": _sha256(art_null)}],
            }
        ),
        encoding="utf-8",
    )
    matched_null, _ = verify_tool_output_exists(project, "genomics", wo_id="WO-002")
    assert matched_null is False

    # 3. Sidecar with matching WO-002 but wrong tool ('pubmed' vs 'gwas') -> rejected
    art_wrong_tool = b'{"pmid": "12345"}'
    (genomics_dir / "pubmed.json").write_bytes(art_wrong_tool)
    (genomics_dir / "pubmed.meta.json").write_text(
        json.dumps(
            {
                "tool": "pubmed",
                "subcommand": "fetch",
                "work_order_id": "WO-002",
                "outputs": [{"path": "pubmed.json", "sha256": _sha256(art_wrong_tool)}],
            }
        ),
        encoding="utf-8",
    )
    matched_wrong_tool, _ = verify_tool_output_exists(
        project, "genomics", wo_id="WO-002", expected_tool="gwas"
    )
    assert matched_wrong_tool is False

    # 4. Sidecar with matching WO-002 AND matching tool 'gwas' -> passes
    art_ok = b'{"gene": "TP53", "p": 1e-12}'
    (genomics_dir / "gwas.json").write_bytes(art_ok)
    (genomics_dir / "gwas.meta.json").write_text(
        json.dumps(
            {
                "tool": "gwas",
                "subcommand": "fetch",
                "work_order_id": "WO-002",
                "outputs": [{"path": "gwas.json", "sha256": _sha256(art_ok)}],
            }
        ),
        encoding="utf-8",
    )
    matched_ok, _ = verify_tool_output_exists(
        project, "genomics", wo_id="WO-002", expected_tool="gwas"
    )
    assert matched_ok is True

    # Also verify _check_deliverables_exist rejects cross-tool deliverable spec
    res_cross = _check_deliverables_exist(
        project,
        {"required_classes": [{"class": "genomics", "tool": "expression"}]},
        wo_id="WO-002",
    )
    assert res_cross["result"] == "fail"


def test_354_triage_ranking_and_top_k_cutoff() -> None:
    """rank_concepts orders candidates deterministically and enforces top-K cutoff without terminating."""

    def _mk_cr(ref: str, statuses: list[str], errors: list[str] | None = None) -> ConceptTriageResult:
        ws = WorkstreamResult(
            workstream="manufacturing",
            concept_ref=ref,
            assessments=[{"evidence_status": s} for s in statuses],
            errors=errors or [],
        )
        return ConceptTriageResult(
            concept_ref=ref,
            concept_id=ref.split("-r")[0],
            workstream_results={"manufacturing": ws},
        )

    c1 = _mk_cr("IC-001-r1", ["contradicted"])  # -3.0
    c2 = _mk_cr("IC-002-r1", ["supported", "supported"])  # +4.0
    c3 = _mk_cr("IC-003-r1", ["supported", "mixed"])  # +2.5
    c4 = _mk_cr("IC-004-r1", ["not_assessed"])  # 0.0

    shortlist, ranking = rank_concepts([c1, c2, c3, c4], max_shortlist=2)

    assert shortlist == ["IC-002-r1", "IC-003-r1"]
    assert [r["concept_ref"] for r in ranking] == [
        "IC-002-r1",
        "IC-003-r1",
        "IC-004-r1",
        "IC-001-r1",
    ]
    assert c2.rank == 1 and c3.rank == 2 and c4.rank == 3 and c1.rank == 4
    # Cutoff concepts are deferred, NEVER auto-terminated (Hard Constraint #4)
    assert c4.disposition == "deferred"
    assert c1.disposition == "deferred"
    assert not c1.is_terminal

    with pytest.raises(ValueError, match="max_shortlist"):
        rank_concepts([c1, c2], max_shortlist=0)
