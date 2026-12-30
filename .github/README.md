# platform-help

Справка платформы 1С:Предприятие 8 как **граф объектов** с гибридным поиском и
MCP-сервером. В одной базе несколько версий платформы; один вызов `object`
возвращает сигнатуру, параметры, типы, членов, примеры, «см. также» и историю
объекта по всем версиям. Поиск — шесть FTS-каналов + dense/sparse/ColBERT +
cross-encoder реранк; качество зафиксировано на golden и слепом наборах. UI
нет — сервис рассчитан на агента.

## Быстрый старт (прод-развёртывание)

`compose.yaml` разворачивает **готовый образ из ghcr** (без сборки). ghcr
требует логин токеном со scope `read:packages`:

```sh
echo "$GHCR_PAT" | docker login ghcr.io -u grevinden --password-stdin
docker compose up -d
```

MCP (streamable HTTP) — `http://localhost:43432/mcp`.

Альтернатива без compose:

```sh
docker run --rm -p 8000:8000 ghcr.io/grevinden/platform-help:latest   # или пиннинг: 8.3.27.2490-ux25
```

stdio для клиентов, запускающих процесс сами: `docker run -i … stdio`.

## Подключение MCP

```json
{
  "mcp": {
    "servers": {
      "platform-help": { "type": "remote", "url": "http://localhost:43432/mcp" }
    }
  }
}
```

Инструменты: `search`, `object`, `graph`, read-only `sql`, `feedback`.
Ресурсы: `help://stats`, `help://versions`, `help://schema`, `help://relations`.

## Подробная документация

- [docs/install.md](../docs/install.md) — установка и развёртывание, данные, конфигурация
- [docs/usage.md](../docs/usage.md) — инструменты и UX-контракт ответов
- [docs/architecture.md](../docs/architecture.md) — граф, поиск, версии, качество
- [docs/build.md](../docs/build.md) — сборка базы и образов, релизный конвейер
- [docs/changelog.md](../docs/changelog.md) — история ux8–ux25
- [README.md](../README.md) — подробный документ проекта (это описание — его витрина)