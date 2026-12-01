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

"""OS-level network-namespace isolation for Phase-2 subprocesses (#349).

The in-process ``oase.core.http.forbid_network()`` latch only guards calls
routed through ``oase.core.http.request()``; child subprocesses (``Rscript``,
external binaries, ``urllib``, raw sockets) bypass a Python module boolean.

This module provides Linux network-namespace isolation via ``unshare -rn``
(unprivileged user + network namespace) or ``unshare --net`` (CAP_SYS_ADMIN).
In strict mode (the default for :func:`wrap_command` and :func:`run_isolated`),
unavailability of ``unshare`` or kernel namespace support raises
:class:`NetnsUnavailableError` (a :class:`PhaseContractError`) rather than
silently falling back to an unisolated network.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .errors import PhaseContractError


class NetnsUnavailableError(PhaseContractError):
    """OS-level network-namespace isolation was required but is unavailable."""


@dataclass(frozen=True)
class NetnsProbeResult:
    """Result of probing ``unshare`` network-namespace capability."""

    available: bool
    unshare_bin: str | None
    flags: tuple[str, ...]
    detail: str


_phase_two_reason: str | None = None
_phase_two_strict: bool = False


def is_strict_mode() -> bool:
    """Return True when strict Phase-2 netns enforcement is enabled via env."""
    val = os.environ.get("OASE_PHASE2_NETNS_STRICT", "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def phase_two_active() -> str | None:
    """Return the active Phase-2 isolation reason, or None if inactive."""
    return _phase_two_reason


def reset_phase_two_isolation() -> None:
    """Clear the Phase-2 isolation latch (intended for test cleanup)."""
    global _phase_two_reason, _phase_two_strict
    _phase_two_reason = None
    _phase_two_strict = False


def probe_netns(*, unshare_bin: str | None = None) -> NetnsProbeResult:
    """Probe whether OS network-namespace isolation is available.

    Tries ``unshare -rn true`` (unprivileged user + network namespace) first,
    then ``unshare --net true`` (privileged network namespace).  Never raises;
    callers decide whether unavailability is fatal (strict mode) or advisory.
    """
    resolved = unshare_bin if unshare_bin is not None else shutil.which("unshare")
    if not resolved:
        return NetnsProbeResult(
            available=False,
            unshare_bin=None,
            flags=(),
            detail="unshare binary not found on PATH",
        )

    errors: list[str] = []
    for flags in (("-r", "-n"), ("--net",)):
        try:
            proc = subprocess.run(
                [resolved, *flags, "true"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except OSError as exc:
            return NetnsProbeResult(
                available=False,
                unshare_bin=resolved,
                flags=(),
                detail=f"failed to execute {resolved}: {exc}",
            )
        except subprocess.TimeoutExpired:
            errors.append(f"{' '.join(flags)}: timed out")
            continue

        if proc.returncode == 0:
            return NetnsProbeResult(
                available=True,
                unshare_bin=resolved,
                flags=flags,
                detail=f"isolated via {resolved} {' '.join(flags)}",
            )
        stderr = (proc.stderr or proc.stdout or "").strip()
        errors.append(
            f"{' '.join(flags)} exited {proc.returncode}: {stderr or 'unknown error'}"
        )

    return NetnsProbeResult(
        available=False,
        unshare_bin=resolved,
        flags=(),
        detail="; ".join(errors) or "unshare probe failed",
    )


def wrap_command(
    cmd: Sequence[str],
    *,
    strict: bool = True,
    unshare_bin: str | None = None,
) -> list[str]:
    """Wrap *cmd* in an isolated Linux network namespace.

    Parameters
    ----------
    cmd:
        Command and arguments to execute without network access.
    strict:
        When ``True`` (default), fail closed with :class:`NetnsUnavailableError`
        if ``unshare`` network-namespace isolation is unavailable.  Never
        silently falls back to an unisolated network in strict mode.
    unshare_bin:
        Optional explicit path to the ``unshare`` executable (for testing or
        custom environments).
    """
    cmd_list = [str(arg) for arg in cmd]
    if not cmd_list:
        raise ValueError("cmd must be a non-empty sequence of arguments")

    probe = probe_netns(unshare_bin=unshare_bin)
    if probe.available and probe.unshare_bin is not None:
        return [probe.unshare_bin, *probe.flags, "--", *cmd_list]

    if strict:
        raise NetnsUnavailableError(
            "OS-level Phase-2 network namespace isolation (unshare) is unavailable",
            detail=probe.detail,
            remedy=(
                "run on Linux with util-linux `unshare` and unprivileged user "
                "namespaces enabled (`sysctl kernel.unprivileged_userns_clone=1`), "
                "or grant CAP_SYS_ADMIN for `unshare --net`"
            ),
        )

    return cmd_list


def run_isolated(
    cmd: Sequence[str],
    *,
    strict: bool = True,
    unshare_bin: str | None = None,
    **subprocess_kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """Execute *cmd* inside an isolated network namespace via ``subprocess.run``."""
    wrapped = wrap_command(cmd, strict=strict, unshare_bin=unshare_bin)
    return subprocess.run(wrapped, **subprocess_kwargs)


def activate_phase_two_isolation(
    reason: str,
    *,
    strict: bool | None = None,
    unshare_bin: str | None = None,
) -> NetnsProbeResult:
    """Latch Phase-2 OS network isolation alongside ``http.forbid_network``.

    When *strict* is ``True`` (or ``OASE_PHASE2_NETNS_STRICT=1`` when *strict*
    is ``None``), immediately probes ``unshare`` and raises
    :class:`NetnsUnavailableError` if OS network isolation is unavailable.
    """
    global _phase_two_reason, _phase_two_strict
    effective_strict = is_strict_mode() if strict is None else strict
    probe = probe_netns(unshare_bin=unshare_bin)
    if effective_strict and not probe.available:
        raise NetnsUnavailableError(
            f"strict Phase-2 network isolation failed for: {reason}",
            detail=probe.detail,
            remedy=(
                "enable Linux user/network namespaces for `unshare -rn` or "
                "`unshare --net`, or unset OASE_PHASE2_NETNS_STRICT"
            ),
        )
    _phase_two_reason = reason
    _phase_two_strict = effective_strict
    return probe


def run_phase_two_subprocess(
    cmd: Sequence[str],
    *,
    strict: bool = True,
    unshare_bin: str | None = None,
    **subprocess_kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """Run a subprocess with OS network isolation whenever Phase-2 is active."""
    from . import http

    if _phase_two_reason or http.network_forbidden():
        return run_isolated(
            cmd,
            strict=strict,
            unshare_bin=unshare_bin,
            **subprocess_kwargs,
        )
    return subprocess.run([str(arg) for arg in cmd], **subprocess_kwargs)
