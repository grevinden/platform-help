#!/bin/sh
# Run the MCP server by default; pass a CLI subcommand to do something else.
#
#   docker run image                      streamable HTTP on $PORT (8000)
#   docker run -i image stdio             MCP over stdio
#   docker run -v /hbk:/hbk image build --hbk-root /hbk
#   docker run image stats
set -eu

DB=${PLATFORM_HELP_DB:-/data/db}
SIDECAR=${PLATFORM_HELP_SIDECAR:-/data/sidecar}
EMBED_URL=${PLATFORM_HELP_EMBED_URL:-http://192.168.1.99:60174}

command=${1:-serve}
[ $# -gt 0 ] && shift

case "$command" in
    build)
        exec platform-help build --db "$DB" --sidecar "$SIDECAR" --embed-url "$EMBED_URL" "$@"
        ;;
    stats)
        exec platform-help stats --db "$DB" --sidecar "$SIDECAR" "$@"
        ;;
    stdio)
        exec platform-help serve --db "$DB" --sidecar "$SIDECAR" --embed-url "$EMBED_URL" --transport stdio "$@"
        ;;
    serve)
        exec platform-help serve --db "$DB" --sidecar "$SIDECAR" --embed-url "$EMBED_URL" \
            --host 0.0.0.0 --port "${PORT:-8000}" "$@"
        ;;
    *)
        exec platform-help "$command" "$@"
        ;;
esac
