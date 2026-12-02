"""
CS 7050 run receipt -- Fall 2026
Kennesaw State University / National Research Platform (NRP)

Every GPU run for your project must be wrapped in this recorder. It writes a
signed-ish JSON receipt to the shared course directory so the instructor can
confirm the run happened, on which GPU, and for how long.

USAGE (the only two lines you need):

    from cs7050_receipt import record_run

    with record_run("lora-sft-v3", netid="jdoe12"):
        train()          # <-- your actual work goes here

That's it. On exit it prints a short receipt block. Paste that block into your
report appendix.

You may also call it around a script from the command line:

    python -m cs7050_receipt --netid jdoe12 --label baseline -- python train.py

NOTES
- The receipt records your JupyterHub identity from the environment, not from
  what you type, so the netid you declare is cross-checked automatically.
- Runs shorter than MIN_CREDITED_SECONDS are recorded but not counted toward
  the project compute requirement. Don't pad runs; it is obvious in the data.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "cs7050-receipt-1"
COURSE = "CS7050-F26"

# Shared CephFS mount configured in the JupyterHub deployment.
SHARED_ROOT = Path(os.environ.get("CS7050_RECEIPT_DIR", "/home/shared/cs7050/receipts"))
LOCAL_FALLBACK = Path.home() / ".cs7050" / "receipts"

# Runs below this are logged but flagged as trivial.
MIN_CREDITED_SECONDS = 120


# --------------------------------------------------------------------------
# environment probes
# --------------------------------------------------------------------------

def _sh(cmd: list[str], timeout: int = 15) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def probe_gpus() -> list[dict]:
    """Query nvidia-smi. Returns [] on a CPU-only pod."""
    fields = "index,name,uuid,memory.total,driver_version,compute_cap"
    raw = _sh(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader"])
    if not raw:
        return []
    gpus = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        gpus.append({
            "index": parts[0],
            "name": parts[1],
            "uuid": parts[2],
            "memory_total": parts[3],
            "driver_version": parts[4],
            "compute_capability": parts[5] if len(parts) > 5 else None,
        })
    return gpus


def probe_torch() -> dict:
    info = {"available": False}
    try:
        import torch  # noqa
        info["available"] = True
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        info["device_count"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if torch.cuda.is_available():
            info["device_name"] = torch.cuda.get_device_name(0)
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def peak_gpu_memory_bytes() -> int | None:
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.max_memory_allocated())
    except Exception:
        pass
    return None


def identity() -> dict:
    """Ground-truth identity, taken from the pod, not from user input."""
    return {
        # Set by JupyterHub from your CILogon (KSU NetID) login.
        "jupyterhub_user": os.environ.get("JUPYTERHUB_USER"),
        "jupyterhub_server": os.environ.get("JUPYTERHUB_SERVER_NAME"),
        # Pod name, e.g. jupyter-jdoe12-40kennesaw-2eedu
        "pod": os.environ.get("HOSTNAME") or socket.gethostname(),
        "node": os.environ.get("NODE_NAME"),
        "namespace": os.environ.get("POD_NAMESPACE") or os.environ.get("CS7050_NAMESPACE"),
        "os_user": getpass.getuser(),
        "python": platform.python_version(),
    }


def _hash_file(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def _entrypoint() -> dict:
    """Best effort record of what code was run."""
    ep = {"argv": sys.argv[:8]}
    try:
        main_file = getattr(sys.modules.get("__main__"), "__file__", None)
        if main_file:
            p = Path(main_file).resolve()
            ep["file"] = str(p)
            ep["sha256"] = _hash_file(p)
    except Exception:
        pass
    # Notebook name, if JupyterLab exposes it
    nb = os.environ.get("JPY_SESSION_NAME")
    if nb:
        ep["notebook"] = nb
    return ep


def _receipt_dir() -> Path:
    for candidate in (SHARED_ROOT, LOCAL_FALLBACK):
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".writetest"
            probe.write_text("ok")
            probe.unlink()
            return candidate
        except Exception:
            continue
    raise RuntimeError(
        "Cannot write a receipt anywhere. Check that /home/shared is mounted, "
        "then post in the course Teams channel."
    )


# --------------------------------------------------------------------------
# main API
# --------------------------------------------------------------------------

@contextmanager
def record_run(label: str, netid: str, notes: str = "", require_gpu: bool = True):
    """Wrap a unit of GPU work and emit a receipt.

    label      short slug for this run, e.g. "lora-r16-3ep"
    netid      your KSU NetID (cross-checked against your login)
    notes      optional one line describing what changed vs the last run
    require_gpu  warn loudly if no GPU was actually attached
    """
    run_id = uuid.uuid4().hex[:12]
    ident = identity()
    gpus = probe_gpus()
    torch_info = probe_torch()

    if require_gpu and not gpus:
        print(
            "\n  !!  No GPU detected in this pod. This run will be logged as CPU-only\n"
            "      and will NOT count toward the project compute requirement.\n"
            "      Stop your server and restart it with a GPU profile.\n",
            file=sys.stderr,
        )

    started = time.time()
    status = "ok"
    error = None
    try:
        yield run_id
    except BaseException as exc:          # record failures too -- they count
        status = "failed"
        error = f"{type(exc).__name__}: {exc}"[:500]
        raise
    finally:
        ended = time.time()
        wall = ended - started
        receipt = {
            "schema": SCHEMA_VERSION,
            "course": COURSE,
            "run_id": run_id,
            "label": label,
            "declared_netid": netid.strip().lower(),
            "notes": notes,
            "status": status,
            "error": error,
            "started_utc": datetime.fromtimestamp(started, timezone.utc).isoformat(),
            "ended_utc": datetime.fromtimestamp(ended, timezone.utc).isoformat(),
            "wall_seconds": round(wall, 2),
            "gpu_count": len(gpus),
            "gpu_seconds": round(wall * max(len(gpus), 0), 2),
            "credited": bool(gpus) and wall >= MIN_CREDITED_SECONDS and status == "ok",
            "peak_gpu_memory_bytes": peak_gpu_memory_bytes(),
            "identity": ident,
            "gpus": gpus,
            "torch": torch_info,
            "entrypoint": _entrypoint(),
        }
        # identity cross-check
        hub_user = (ident.get("jupyterhub_user") or "").lower()
        receipt["netid_matches_login"] = (
            None if not hub_user else receipt["declared_netid"] in hub_user
        )

        outdir = _receipt_dir() / receipt["declared_netid"]
        outdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.fromtimestamp(started, timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = outdir / f"{stamp}_{label[:40]}_{run_id}.json"
        path.write_text(json.dumps(receipt, indent=2, sort_keys=True))

        _print_receipt(receipt, path)


def _print_receipt(r: dict, path: Path) -> None:
    gpu = r["gpus"][0]["name"] if r["gpus"] else "none (CPU only)"
    mins = r["wall_seconds"] / 60
    lines = [
        "",
        "=" * 62,
        f" CS 7050 RUN RECEIPT   {r['run_id']}",
        "=" * 62,
        f" label        {r['label']}",
        f" netid        {r['declared_netid']}",
        f" login        {r['identity'].get('jupyterhub_user') or '(unknown)'}",
        f" pod          {r['identity'].get('pod')}",
        f" gpu          {gpu} x{r['gpu_count']}",
        f" gpu uuid     {r['gpus'][0]['uuid'] if r['gpus'] else '-'}",
        f" wall time    {mins:.1f} min",
        f" status       {r['status']}",
        f" credited     {'YES' if r['credited'] else 'NO'}",
        f" saved        {path}",
        "=" * 62,
        "",
    ]
    print("\n".join(lines))


# --------------------------------------------------------------------------
# CLI wrapper:  python -m cs7050_receipt --netid X --label Y -- python train.py
# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Wrap a command in a CS 7050 run receipt.")
    ap.add_argument("--netid", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("cmd", nargs=argparse.REMAINDER,
                    help="command to run, after a bare --")
    args = ap.parse_args()

    cmd = [c for c in args.cmd if c != "--"]
    if not cmd:
        ap.error("no command given; put it after a bare --")

    with record_run(args.label, netid=args.netid, notes=args.notes):
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
