"""Verify that IPDiff/ and DecompDiff/ copies of schedules.py match
targetdiff/models/schedules.py.

Called at the start of fast sampling scripts before loading checkpoints.
Raises ScheduleDriftError on mismatch.
"""
import hashlib
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent

CANONICAL = _REPO_ROOT / 'targetdiff' / 'models' / 'schedules.py'
REGISTERED_COPIES = [
    _REPO_ROOT / 'IPDiff' / 'models' / 'schedules.py',
    _REPO_ROOT / 'DecompDiff' / 'models' / 'schedules.py',
]


class ScheduleDriftError(RuntimeError):
    """Raised when a registered copy of schedules.py diverges from canonical."""
    pass


def _hash_body(path: Path) -> str:
    """Compute SHA-256 of a file, ignoring a leading two-line SYNC header."""
    lines = path.read_bytes().splitlines(keepends=True)
    if (lines and lines[0].startswith(b'# SYNC_FROM:')
            and len(lines) >= 2 and lines[1].startswith(b'# SYNC_SHA256:')):
        body = b''.join(lines[2:])
    else:
        body = b''.join(lines)
    return hashlib.sha256(body).hexdigest()


def _expected_hash_in_copy(path: Path) -> str:
    """Extract the SYNC_SHA256 declaration from a copy file's header."""
    lines = path.read_bytes().splitlines(keepends=True)
    if (lines and lines[0].startswith(b'# SYNC_FROM:')
            and len(lines) >= 2 and lines[1].startswith(b'# SYNC_SHA256:')):
        return lines[1].decode().strip().split(':', 1)[1].strip()
    raise ScheduleDriftError(
        f"Copy {path} missing SYNC header - must have:\n"
        f"  # SYNC_FROM: targetdiff/models/schedules.py\n"
        f"  # SYNC_SHA256: <64 hex chars>"
    )


def check_schedules_sync():
    """Raise ScheduleDriftError if any registered copy diverges from canonical."""
    if not CANONICAL.exists():
        raise ScheduleDriftError(f"Canonical file missing: {CANONICAL}")
    canonical_hash = _hash_body(CANONICAL)
    for copy_path in REGISTERED_COPIES:
        if not copy_path.exists():
            raise ScheduleDriftError(f"Registered copy missing: {copy_path}")
        copy_body_hash = _hash_body(copy_path)
        declared = _expected_hash_in_copy(copy_path)
        if copy_body_hash != canonical_hash:
            raise ScheduleDriftError(
                f"Drift detected in {copy_path}:\n"
                f"  expected (canonical): {canonical_hash}\n"
                f"  got (copy body):      {copy_body_hash}\n"
                f"  declared in header:   {declared}"
            )
        if declared != canonical_hash:
            raise ScheduleDriftError(
                f"Header hash mismatch in {copy_path}:\n"
                f"  declared:  {declared}\n"
                f"  canonical: {canonical_hash}"
            )


if __name__ == '__main__':
    check_schedules_sync()
    print('Schedule sync OK.')
