"""Build the pinned TensorFold CUDA native binary under tf_cache."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .config import Settings


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    subprocess.run(cmd, cwd=cwd, check=True)


def _ensure_checkout(s: Settings) -> Path:
    work = s.tf_cache_dir / "builds" / f"{s.tensorfold_sha[:12]}-sm{s.sm}"
    if (work / "build.zig").is_file():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=work, text=True).strip()
        if head == s.tensorfold_sha:
            return work
        raise RuntimeError(f"existing build dir {work} is at {head}, expected {s.tensorfold_sha}")

    work.parent.mkdir(parents=True, exist_ok=True)
    local_src = s.path(s.tensorfold_src) if s.tensorfold_src else None
    if local_src and (local_src / ".git").exists():
        # Fetch if needed, then add a detached worktree at the pinned SHA.
        check = subprocess.run(["git", "cat-file", "-e", f"{s.tensorfold_sha}^{{commit}}"], cwd=local_src)
        if check.returncode != 0:
            _run(["git", "fetch", s.tensorfold_repo, s.tensorfold_branch], cwd=local_src)
        _run(["git", "worktree", "add", "--detach", str(work), s.tensorfold_sha], cwd=local_src)
        return work

    _run(["git", "clone", "--branch", s.tensorfold_branch, "--single-branch", s.tensorfold_repo, str(work)])
    _run(["git", "checkout", "--detach", s.tensorfold_sha], cwd=work)
    return work


def ensure_binary(s: Settings, *, rebuild: bool = False) -> Path:
    if s.binary:
        p = s.path(s.binary)
        if not p.is_file():
            raise RuntimeError(f"configured binary does not exist: {p}")
        return p

    binary = s.binary_path
    if binary.is_file() and not rebuild:
        return binary

    zig = s.path(s.zig) if s.zig else Path(shutil.which("zig") or "")
    if not zig.is_file():
        raise RuntimeError(f"Zig 0.17.0 binary not found at {s.zig!r}; set [engine].zig in local.toml")
    nvcc = s.path(s.nvcc) if s.nvcc else Path(shutil.which("nvcc") or "")
    if not nvcc.is_file():
        raise RuntimeError(f"nvcc not found at {s.nvcc!r}; set [engine].nvcc in local.toml")

    work = _ensure_checkout(s)
    _run(
        [str(zig), "build", "native", f"-Dnvcc={nvcc}", f"-Dsm={s.sm}"],
        cwd=work,
    )
    if not binary.is_file():
        raise RuntimeError(f"zig build succeeded but expected binary not found at {binary}")
    return binary
