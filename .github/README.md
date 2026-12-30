# platform-help

Справка платформы 1С:Предприятие 8 как **граф объектов** с гибридным поиском и
MCP-сервером. В одной базе несколько версий платформы; один вызов `object`
возвращает сигнатуру, параметры, типы, членов, примеры, «см. также» и историю
объекта по всем версиям. Поиск — шесть FTS-каналов + dense/sparse/ColBERT +
cross-encoder реранк; качество зафиксировано на golden и слепом наборах. UI
нет — сервис рассчитан на агента.

## Быстрый старт (прод-развёртывание)

Нужны Docker (compose v2) и **запущенная служба расчёта векторов**
(эмбеддинги + реранк) — [onesmcp-embeddings](https://github.com/grevinden/onesmcp-embeddings),
устанавливается заранее; её адрес задаётся переменной `PLATFORM_HELP_EMBED_URL`
(по умолчанию `http://192.168.1.99:60174`). Свободное место на диске — ~70 ГБ:
compose тянет **готовый образ из ghcr**, на машине ничего не собирается.

Репозиторий и образ **публичны — ключи и логин не нужны**. Одна команда
(без клонирования репозитория):

```sh
docker compose -p platform-help -f <(curl -fsSL https://raw.githubusercontent.com/grevinden/platform-help/main/compose.yaml) up -d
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