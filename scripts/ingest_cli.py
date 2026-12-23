#!/usr/bin/env python3
"""Ingest every file in a directory by calling the running API's /ingest
endpoint.

The API reads these files from its OWN filesystem, not yours -- it does not
receive file contents over HTTP, just path strings, and then opens those
paths itself. That's fine if you're running the API directly on your
machine (`uvicorn app.main:app`), since you and the API see the same
filesystem. It is NOT fine if the API is running inside the Docker Compose
setup from this README, because a path like `/home/you/rag-pipeline/sample_docs/foo.md`
means nothing inside the container -- the container only sees whatever is
explicitly bind-mounted into it.

That's what --remote-dir is for: it tells this script "the directory I'm
pointing you at, as the API process will see it," which is different from
"as I see it on my own machine." docker-compose.yml mounts ../sample_docs
to /srv/sample_docs and ../data to /srv/data inside the api container, so:

    # API running in Docker Compose (the quickstart path):
    python scripts/ingest_cli.py ../sample_docs --remote-dir /srv/sample_docs

    # API running directly on your machine (no Docker, same filesystem):
    python scripts/ingest_cli.py ../sample_docs
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", help="Directory of files to ingest, as it exists on THIS machine")
    parser.add_argument(
        "--remote-dir",
        default=None,
        help=(
            "How that same directory appears to the API process (see the module "
            "docstring above). Defaults to the local directory's own absolute path, "
            "which is correct only when the API shares your filesystem, i.e. you're "
            "running it directly rather than through docker-compose."
        ),
    )
    parser.add_argument("--api", default="http://localhost:8000", help="Base URL of the running RAG API")
    args = parser.parse_args()

    directory = Path(args.directory)
    if not directory.is_dir():
        print(f"not a directory: {directory}", file=sys.stderr)
        return 1

    local_base = directory.resolve()
    remote_base = Path(args.remote_dir) if args.remote_dir else local_base

    local_files = [p for p in sorted(directory.rglob("*")) if p.is_file()]
    if not local_files:
        print(f"no files found under {directory}", file=sys.stderr)
        return 1

    # Walk the directory on THIS machine (to find out which files exist), but
    # send the API the path each file will have from ITS point of view.
    paths = [str(remote_base / p.resolve().relative_to(local_base)) for p in local_files]

    print(f"ingesting {len(paths)} file(s) via {args.api}/ingest ...")
    if args.remote_dir:
        print(f"(sending paths under {remote_base}, as the API will see them)")
    resp = httpx.post(f"{args.api}/ingest", json={"paths": paths}, timeout=300.0)
    resp.raise_for_status()
    result = resp.json()
    print(f"documents ingested: {result['documents_ingested']}")
    print(f"chunks indexed:     {result['chunks_indexed']}")
    if result["skipped"]:
        print("skipped:")
        for s in result["skipped"]:
            print(f"  - {s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
