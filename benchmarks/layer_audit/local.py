"""Owner-only, filesystem-only storage for explicitly authorized diagnostic content."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import stat
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
PRIVATE = ROOT / "_local"
RUN_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,79}")
IST = timezone(timedelta(hours=5, minutes=30), "IST")
RETENTION_DAYS = 7
SID = re.compile(r"S-1-(?:\d+-)*\d+")


def run_stamp() -> str:
    return datetime.now(IST).strftime("%Y%m%d-%H%M%S")


def lock_directory(path: Path) -> None:
    if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
        raise ValueError("A diagnostic directory may not be redirected.")
    if os.name != "nt":
        path.chmod(stat.S_IRWXU)
        return
    flags = subprocess.CREATE_NO_WINDOW
    identity = subprocess.check_output(["whoami.exe", "/user", "/fo", "csv", "/nh"],
                                       text=True, creationflags=flags, timeout=10)
    sid = next(csv.reader(identity.splitlines()))[-1]
    if not SID.fullmatch(sid):
        raise ValueError("Could not identify the local owner for diagnostic storage.")
    # A local operator can be explicitly named when the offline workspace and
    # network-approved process run as different Windows users.
    access = path / ".authorized-local-sids.json"
    principals = set(json.loads(access.read_text(encoding="utf-8"))) if access.is_file() else {sid}
    if sid not in principals or not all(isinstance(item, str) and SID.fullmatch(item) for item in principals):
        raise PermissionError("The current Windows identity is outside the authorized local audit principals.")
    grants = [f"*{item}:(OI)(CI)F" for item in sorted(principals)]
    subprocess.run(["icacls.exe", str(path), "/grant:r", *grants,
                    "/inheritance:r"], check=True, capture_output=True, creationflags=flags, timeout=15)
    verify = ("$acl=Get-Acl -LiteralPath $env:AIRALEXO_AUDIT_ACL_PATH; "
              "foreach($entry in $acl.Access){"
              "$id=$entry.IdentityReference.Translate([Security.Principal.SecurityIdentifier]).Value; "
              "Write-Output ($id+'|'+$entry.AccessControlType+'|'+$entry.FileSystemRights+'|'+$entry.IsInherited)}")
    listed = subprocess.check_output(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", verify],
                                    env={**os.environ, "AIRALEXO_AUDIT_ACL_PATH": str(path)},
                                    text=True, creationflags=flags, timeout=15)
    if set(listed.splitlines()) != {f"{item}|Allow|FullControl|False" for item in principals}:
        raise PermissionError("The diagnostic directory grants access outside the authorized local principals.")


def private_root() -> Path:
    PRIVATE.mkdir(mode=0o700, exist_ok=True)
    if PRIVATE.resolve() != PRIVATE:
        raise ValueError("The diagnostic root must stay in the project.")
    lock_directory(PRIVATE)
    return PRIVATE


def create_run(run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Use an audit run name from the local CLI.")
    path = private_root() / run_id
    path.mkdir(mode=0o700)
    return path


def read_run(run_id: str) -> Path:
    if not RUN_ID.fullmatch(run_id):
        raise ValueError("Invalid audit run name.")
    path = private_root() / run_id
    if path.resolve() != path or not path.is_dir():
        raise ValueError("The diagnostic run was not found.")
    return path


def delete_run(run_id: str) -> None:
    directory = read_run(run_id)
    # Python's Windows rmtree removes directory junctions without following them.
    shutil.rmtree(directory)


def expired_runs() -> list[str]:
    cutoff = datetime.now().timestamp() - RETENTION_DAYS * 86400
    return sorted(path.name for path in private_root().iterdir()
                  if RUN_ID.fullmatch(path.name) and path.is_dir() and path.resolve() == path
                  and path.stat().st_mtime < cutoff)


def write_json(path: Path, value: object, *, exclusive: bool = False) -> None:
    with path.open("x" if exclusive else "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
