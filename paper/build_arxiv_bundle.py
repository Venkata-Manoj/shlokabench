"""Package a self-contained arXiv LaTeX upload tarball (paper/shlokabench_arxiv.tar.gz).

Includes ONLY main.tex, generated main.bbl, references.bib, acl.sty, acl_natbib.bst,
tables/*.tex, and figures/*.pdf, normalized with POSIX paths for clean arXiv compilation.
"""

from __future__ import annotations

import argparse
import io
import os
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "paper"
DEFAULT_OUT = PAPER_DIR / "shlokabench_arxiv.tar.gz"


def _add_file(tf: tarfile.TarFile, src: Path, arcname: str) -> None:
    data = src.read_bytes()
    ti = tarfile.TarInfo(name=arcname)
    ti.size = len(data)
    ti.mode = 0o644
    ti.mtime = 1764950400  # deterministic timestamp
    tf.addfile(ti, io.BytesIO(data))


def build_bundle(out_path: Path = DEFAULT_OUT, ensure_bbl: bool = True) -> Path:
    bbl_path = PAPER_DIR / "main.bbl"
    if ensure_bbl and not bbl_path.exists():
        # Generate main.bbl cleanly via WSL tectonic if available
        cmd = [
            "wsl",
            "--cd",
            "/mnt/e/plugin-1/shlokabench/paper",
            "-e",
            "env",
            "SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt",
            "/home/bsuha/.local/bin/tectonic",
            "-X",
            "compile",
            "main.tex",
            "--keep-intermediates",
            "--keep-logs",
        ]
        subprocess.run(cmd, check=True)

    required_root = ["main.tex", "main.bbl", "references.bib", "acl.sty", "acl_natbib.bst"]
    for name in required_root:
        if not (PAPER_DIR / name).exists():
            raise FileNotFoundError(f"Missing required arXiv source file: {PAPER_DIR / name}")

    table_files = sorted((PAPER_DIR / "tables").glob("*.tex"))
    fig_files = sorted((PAPER_DIR / "figures").glob("*.pdf"))
    if not table_files or not fig_files:
        raise FileNotFoundError("Missing paper/tables/*.tex or paper/figures/*.pdf files.")

    files: list[tuple[Path, str]] = [(PAPER_DIR / n, n) for n in required_root]
    files.extend((p, f"tables/{p.name}") for p in table_files)
    files.extend((p, f"figures/{p.name}") for p in fig_files)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_path, "w:gz") as tf:
        for src, arcname in files:
            _add_file(tf, src, arcname)

    print(f"Created arXiv bundle: {out_path} ({out_path.stat().st_size} bytes, {len(files)} files)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ShlokaBench arXiv upload tarball.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-compile-bbl", action="store_true", help="Do not invoke tectonic to generate main.bbl.")
    args = parser.parse_args()
    build_bundle(args.out, ensure_bbl=not args.no_compile_bbl)


if __name__ == "__main__":
    main()
