"""Command line entry point: build the database, serve MCP, inspect stats."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from .build import DEFAULT_EMBED_URL, DEFAULT_EXTRACTOR, build
from .evaluate import DEFAULT_GOLDEN, evaluate, load_cases
from .pack import pack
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
        reuse_corpora=args.reuse_corpora,
        data_roots=args.data,
        cache_paths=args.cache,
        cache_out=args.cache_out,
        offline=args.offline,
        limit=args.limit,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _pack(args: argparse.Namespace) -> int:
    versions = (
        [item.strip() for item in args.versions.split(",") if item.strip()]
        if args.versions
        else None
    )
    summary = pack(
        args.db,
        args.sidecar,
        args.corpora,
        args.out,
        versions=versions,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _serve(args: argparse.Namespace) -> int:
    searcher = Searcher(
        args.db,
        args.sidecar,
        embed_url=args.embed_url,
        rerank=not args.no_rerank,
        rerank_pool=args.rerank_pool,
    )
    # Bring rerank/embedding services out of cold state before accepting
    # connections, so the first search ranks like every later one
    # (audit R56 / fb-3cd53a16d130).
    warmed = searcher.warmup()
    print(f"Разогрев сервисов: {warmed}", flush=True)
    # Warm state decays between requests: the backend answers in milliseconds
    # when hot and stalls to seconds after idle, landing on the agent's call as
    # a degraded answer. Keep it hot in the background and report the state in
    # help://stats (backend_keepalive). --keepalive 0 disables the thread.
    if getattr(args, "keepalive", 20.0) > 0 and searcher.embed is not None:
        searcher.start_keepalive(args.keepalive)
        print(f"Фоновый прогрев бэкенда: каждые {args.keepalive} с", flush=True)
    mcp = create_server(searcher, name=args.name, feedback_path=args.feedback_path)
    try:
        if args.transport == "stdio":
            mcp.run("stdio")
        else:
            import uvicorn

            from .server import RussianTransportErrorsMiddleware

            app = mcp.streamable_http_app(
                streamable_http_path=args.path,
                json_response=args.json_response,
                host=args.host,
            )
            # Session-less traffic gets a Russian JSON-RPC error instead of
            # the SDK's English text (audit R48).
            app.add_middleware(RussianTransportErrorsMiddleware, path=args.path)
            uvicorn.run(
                app,
                host=args.host,
                port=args.port,
                log_level=mcp.settings.log_level.lower(),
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


def _eval(args: argparse.Namespace) -> int:
    searcher = Searcher(
        args.db,
        args.sidecar,
        embed_url=args.embed_url,
        rerank=not args.no_rerank,
        rerank_pool=args.rerank_pool,
    )
    try:
        cases = load_cases(args.golden)
        report = evaluate(searcher, cases, limit=args.limit, pool=args.pool)
    finally:
        searcher.close()
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    print(text)
    summary = report.get("summary") or {}
    if args.fail_under_mrr is not None and summary.get("mrr@k", 0.0) < args.fail_under_mrr:
        logging.getLogger("platform_help").error(
            "mrr@%s %.4f below %.4f", args.limit, summary.get("mrr@k", 0.0), args.fail_under_mrr
        )
        return 1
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
        default=None,
        help="каталог с подкаталогами версий: <root>/<version>/shcntx_ru.hbk",
    )
    build_cmd.add_argument("--db", required=True, help="каталог SurrealDB (surrealkv)")
    build_cmd.add_argument("--sidecar", default=None, help="каталог sidecar (ColBERT/sparse)")
    build_cmd.add_argument("--corpus-root", default=None, help="где хранить распакованные корпуса")
    build_cmd.add_argument(
        "--reuse-corpora",
        action="store_true",
        help="не распаковывать hbk: взять готовые корпуса из --corpus-root (json или gzip)",
    )
    build_cmd.add_argument(
        "--data",
        action="append",
        default=[],
        metavar="DIR",
        help="том данных версии: DIR/corpora/<version>/ + DIR/embeddings.db (можно несколько)",
    )
    build_cmd.add_argument(
        "--cache",
        action="append",
        default=[],
        metavar="FILE",
        help="файл кэша эмбеддингов (SQLite) только для чтения",
    )
    build_cmd.add_argument(
        "--cache-out",
        default=None,
        metavar="FILE",
        help="куда дописывать новые векторы (SQLite)",
    )
    build_cmd.add_argument(
        "--offline",
        action="store_true",
        help="не обращаться к сервису: отсутствие вектора в кэше — ошибка",
    )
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

    pack_cmd = sub.add_parser(
        "pack", help="нарезать готовую БД в пер-версионные тома (корпус + кэш векторов)"
    )
    pack_cmd.add_argument("--db", required=True)
    pack_cmd.add_argument("--sidecar", required=True)
    pack_cmd.add_argument("--corpora", required=True, help="каталог с <version>/platform_data.json[.gz]")
    pack_cmd.add_argument("--out", required=True, help="корень томов данных")
    pack_cmd.add_argument(
        "--versions", default=None, help="список версий через запятую (по умолчанию все из манифеста)"
    )
    pack_cmd.set_defaults(func=_pack)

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
    serve_cmd.add_argument(
        "--keepalive",
        type=float,
        default=20.0,
        help="пауза между фоновыми прогревами внешнего бэкенда, с (0 — выключить)",
    )
    serve_cmd.add_argument(
        "--rerank-pool",
        type=int,
        default=10,
        help="сколько кандидатов отдавать cross-encoder (по умолчанию 10; на золотом наборе mrr/ndcg не хуже пула 200)",
    )
    serve_cmd.add_argument("--json-response", action="store_true")
    serve_cmd.add_argument(
        "--feedback-path",
        default=None,
        help=(
            "файл отзывов агентов (по умолчанию feedback.jsonl рядом с --db); "
            "инструмент feedback доступен агентам через MCP"
        ),
    )
    serve_cmd.set_defaults(func=_serve)

    stats_cmd = sub.add_parser("stats", help="показать состав базы")
    stats_cmd.add_argument("--db", required=True)
    stats_cmd.add_argument("--sidecar", required=True)
    stats_cmd.set_defaults(func=_stats)

    eval_cmd = sub.add_parser("eval", help="прогнать золотой набор запросов и посчитать метрики")
    eval_cmd.add_argument("--db", required=True)
    eval_cmd.add_argument("--sidecar", required=True)
    eval_cmd.add_argument("--golden", default=str(DEFAULT_GOLDEN), help="JSON с золотым набором")
    eval_cmd.add_argument("--limit", type=int, default=10, help="k для метрик")
    eval_cmd.add_argument("--pool", type=int, default=50, help="сколько результатов запрашивать")
    eval_cmd.add_argument("--embed-url", default=DEFAULT_EMBED_URL)
    eval_cmd.add_argument("--no-rerank", action="store_true")
    eval_cmd.add_argument(
        "--rerank-pool",
        type=int,
        default=10,
        help="сколько кандидатов отдавать cross-encoder (по умолчанию 10; на золотом наборе mrr/ndcg не хуже пула 200)",
    )
    eval_cmd.add_argument("--output", default=None, help="куда сохранить отчёт JSON")
    eval_cmd.add_argument("--fail-under-mrr", type=float, default=None, help="порог mrr@k")
    eval_cmd.set_defaults(func=_eval)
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
