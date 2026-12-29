"""Workspace identity: repo root, GPU fingerprint, ledger path."""

import hashlib
import subprocess
from pathlib import Path

RSI_DIR_NAME = ".sophia/rsi"


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ".git").exists():
            return parent
    raise SystemExit(f"rsi: no .git found at or above {here}")


def _run(argv: list[str]) -> str:
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=15)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def gpu_identity() -> dict[str, str]:
    line = _run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version",
                 "--format=csv,noheader,nounits"])
    name = cc = driver = "unknown"
    if line:
        parts = [p.strip() for p in line.splitlines()[0].split(",")]
        if len(parts) >= 3:
            name, cc, driver = parts[0], parts[1], parts[2]
    cuda = "n/a"
    nvcc = _run(["nvcc", "--version"])
    for tok in nvcc.split():
        if tok.startswith("release "):
            cuda = tok.removeprefix("release ")
            break
    return {"gpu_name": name, "gpu_cc": cc, "driver": driver, "cuda_ver": cuda}


def workspace_id(root: Path, gpu: dict[str, str]) -> str:
    basis = f"{root}|{gpu['gpu_name']}|{gpu['gpu_cc']}|{gpu['driver']}|{gpu['cuda_ver']}"
    return hashlib.sha256(basis.encode()).hexdigest()[:16]


def rsi_dir(root: Path) -> Path:
    return root / RSI_DIR_NAME


def ledger_path(root: Path, ws_id: str) -> Path:
    return rsi_dir(root) / f"{ws_id}.sqlite"


def artifacts_dir(root: Path) -> Path:
    return rsi_dir(root) / "artifacts"