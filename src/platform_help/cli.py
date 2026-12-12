"""Command line entry point: build the database, serve MCP, inspect stats."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .build import DEFAULT_EMBED_URL, DEFAULT_EXTRACTOR, build
from .search import Searcher
from .server import create_server


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _build(args: argparse.Namespace) -> int:
    manifest = build(
        args.hbk_root,
        args.db,
        corpus_root=args.corpus_root,
        sidecar_path=args.sidecar,
        embed_url=args.embed_url,
        batch_cards=args.batch_cards,
        batch_edges=args.batch_edges,
        workers=args.workers,
        extractor=args.extractor,
        limit=args.limit,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    searcher = Searcher(
        args.db,
        args.sidecar,
        embed_url=args.embed_url,
        rerank=not args.no_rerank,
    )
    mcp = create_server(searcher, name=args.name)
    try:
        if args.transport == "stdio":
            mcp.run("stdio")
        else:
            mcp.run(
                "streamable-http",
                host=args.host,
                port=args.port,
                streamable_http_path=args.path,
                json_response=args.json_response,
            )
    finally:
        searcher.close()
    return 0


def _stats(args: argparse.Namespace) -> int:
    searcher = Searcher(args.db, args.sidecar, embed_url=None, rerank=False)
    try:
        print(json.dumps(searcher.stats(), ensure_ascii=False, indent=2))
    finally:
        searcher.close()
    return 0


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="platform-help",
        description="Справка платформы 1С как граф + гибридный поиск (MCP).",
    )
    root.add_argument("-v", "--verbose", action="store_true", help="подробный лог")
    sub = root.add_subparsers(dest="command", required=True)

    build_cmd = sub.add_parser(
        "build", help="полная пересборка БД из корневого каталога версий"
    )
    build_cmd.add_argument(
        "--hbk-root",
        required=True,
        help="каталог с подкаталогами версий: <root>/<version>/shcntx_ru.hbk",
    )
    build_cmd.add_argument("--db", required=True, help="каталог SurrealDB (surrealkv)")
    build_cmd.add_argument("--sidecar", default=None, help="каталог sidecar (ColBERT/sparse)")
    build_cmd.add_argument("--corpus-root", default=None, help="где хранить распакованные корпуса")
    build_cmd.add_argument("--embed-url", default=DEFAULT_EMBED_URL)
    build_cmd.add_argument("--workers", type=int, default=4)
    build_cmd.add_argument("--batch-cards", type=int, default=64)
    build_cmd.add_argument("--batch-edges", type=int, default=128)
    build_cmd.add_argument(
        "--extractor",
        default=DEFAULT_EXTRACTOR,
        help="html-parser из bsl-analyzer: извлекает корпус из hbk без оверлеев",
    )
    build_cmd.add_argument("--limit", type=int, default=None, help="ограничить число карточек (тест)")
    build_cmd.set_defaults(func=_build)

    serve_cmd = sub.add_parser("serve", help="запустить MCP-сервер")
    serve_cmd.add_argument("--db", required=True)
    serve_cmd.add_argument("--sidecar", required=True)
    serve_cmd.add_argument("--transport", choices=["streamable-http", "stdio"], default="streamable-http")
    serve_cmd.add_argument("--host", default="0.0.0.0")
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.add_argument("--path", default="/mcp")
    serve_cmd.add_argument("--name", default="platform-help")
    serve_cmd.add_argument("--embed-url", default=DEFAULT_EMBED_URL)
    serve_cmd.add_argument("--no-rerank", action="store_true")
    serve_cmd.add_argument("--json-response", action="store_true")
    serve_cmd.set_defaults(func=_serve)

    stats_cmd = sub.add_parser("stats", help="показать состав базы")
    stats_cmd.add_argument("--db", required=True)
    stats_cmd.add_argument("--sidecar", required=True)
    stats_cmd.set_defaults(func=_stats)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    _setup_logging(args.verbose)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        logging.getLogger("platform_help").error("%s", exc)
        if args.verbose:
            raise
        return 1


if __name__ == "__main__":
    sys.exit(main())
