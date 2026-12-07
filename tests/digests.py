"""Compare large file contents by digest.

When a bytes comparison of a large file fails, pytest diffs both values in full. With
``CI=true`` it does not truncate that diff, and a diff of two 100 KB PNGs takes hours. A
sha256 digest checks the same bytes and fails at once.
"""

from hashlib import sha256
from pathlib import Path


def digest(data: bytes | Path) -> str:
    """The sha256 hex digest of ``data``, or of the bytes of the file it names."""
    return sha256(data.read_bytes() if isinstance(data, Path) else data).hexdigest()
