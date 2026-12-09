"""Command line:  ragbot ingest data/pdfs   |   ragbot ask "question"   |   ragbot chat"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import RAGPipeline


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ragbot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="index every PDF in a folder (incremental)")
    ing.add_argument("folder", type=Path, nargs="?", default=Path("data/pdfs"))
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--debug", action="store_true", help="print retrieval details")
    sub.add_parser("chat", help="interactive loop")
    args = ap.parse_args(argv)

    p = RAGPipeline()
    if args.cmd == "ingest":

        def progress(name: str, n: int) -> None:
            print(f"embedding {name} ({n} chunks)…", flush=True)

        for pdf, status in p.ingest(args.folder, on_file=progress).items():
            print(f"{status:>9}  {pdf}")
        print(f"index: {len(p.index.chunks)} chunks")
    elif args.cmd == "ask":
        a = p.ask(args.question)
        print(a.render())
        if args.debug:
            print(json.dumps(a.usage, indent=2))
    else:
        while True:
            try:
                q = input("\nyou> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q:
                print("\nbot> " + p.ask(q).render())


if __name__ == "__main__":
    main()
