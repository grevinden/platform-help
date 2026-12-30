# Установка и запуск

Три способа, от самого быстрого к самому гибкому:

| Способ | Когда выбирать |
|---|---|
| [A. Готовый образ](#a-готовый-образ-docker-run) | Нужен жив MCP-сервер за одну команду. |
| [B. pip + данные релиза](#b-из-исходников--готовые-данные-из-релиза) | Нужен локальный CLI/сервер без Docker, свои пути к базе. |
| [C. compose с готовым образом (прод)](#c-прод-развёртывание-docker-compose-с-готовым-образом) | Продакшен-развёртывание готового образа из ghcr, без сборки на машине. |

Репозиторий и образ **публичны: анонимный pull работает без ключей и логина**
(проверено: манифесты и блобы ghcr отвечают 200 анонимно).

## Что нужно заранее

- Docker (compose v2) и ~70 ГБ свободного места: готовый образ скачивается
  целиком (~31 ГБ сжатых слоёв; ~68 ГБ в хранилище containerd), сборка на
  машине не производится.
- **Запущенная служба расчёта векторов** (эмбеддинги + реранк, bge-m3):
  [onesmcp-embeddings](https://github.com/grevinden/onesmcp-embeddings) —
  установите и запустите её заранее, адрес передайте переменной
  `PLATFORM_HELP_EMBED_URL` (в образе и `compose.yaml` по умолчанию стоит
  `http://192.168.1.99:60174`). Без этой службы сервис работает, но деградирует
  к точному и полнотекстовому каналам (плотный/sparse/ColBERT/реранк
  отключаются с предупреждением в логе).

## A. Готовый образ (docker run)

```sh
docker pull ghcr.io/grevinden/platform-help:8.3.27.2490
docker run --rm -p 8000:8000 ghcr.io/grevinden/platform-help:8.3.27.2490
```

MCP (streamable HTTP) — `http://localhost:8000/mcp`. Версии в теге — новейшая
версия платформы в базе; в образе лежат все версии из `help://versions`.
Стабильный тег последней публикации — `8.3.27.2490-ux25`.

stdio для клиента, который сам запускает процесс:

```sh
docker run --rm -i ghcr.io/grevinden/platform-help:8.3.27.2490 stdio
```

## B. Из исходников + готовые данные из релиза

```sh
git clone https://github.com/grevinden/platform-help.git
cd platform-help
python -m venv .venv
.venv/bin/pip install -e . --group dev
```

Скачайте из [Releases](https://github.com/grevinden/platform-help/releases)
тега `data-8.3.27.2490` файлы `platform-help-db.tar.zst.part-*`,
`platform-help-sidecar.tar.zst.part-*` и `SHA256SUMS.txt`, затем:

```sh
cat platform-help-db.tar.zst.part-* > platform-help-db.tar.zst
cat platform-help-sidecar.tar.zst.part-* > platform-help-sidecar.tar.zst
sha256sum -c SHA256SUMS.txt
mkdir -p data
tar --zstd -xf platform-help-db.tar.zst -C data        # даёт data/db
tar --zstd -xf platform-help-sidecar.tar.zst -C data   # даёт data/sidecar
platform-help serve --db data/db --sidecar data/sidecar
```

## C. Прод-развёртывание (docker compose с готовым образом)

`compose.yaml` указывает опубликованный образ — на машине развёртывания
**ничего не собирается**, compose только тянет образ из ghcr:

```yaml
image: ghcr.io/grevinden/platform-help:latest
```

```sh
docker compose up -d
```

Одна команда, без клонирования репозитория:

```sh
docker compose -p platform-help -f <(curl -fsSL https://raw.githubusercontent.com/grevinden/platform-help/main/compose.yaml) up -d
```

Логин не нужен — образ публичный. Сервер доступен на
`http://localhost:43432/mcp` (порт хоста `43432:8000`). Адрес сервиса
эмбеддингов передаётся переменной `PLATFORM_HELP_EMBED_URL` (значение по
умолчанию совпадает с образом). Для фиксации версии замените `latest` на
пиннинг-тег (например `8.3.27.2490-ux25`).

Публикация образов (локальная сборка полного образа мейнтейнером + push) —
релизный конвейер, он в [docs/build.md](build.md#схема-деплоя-a).

## Подключение MCP

Пример конфигурации клиента (streamable HTTP; путь у `mcp` зависит от клиента —
для OpenCode это секция `mcp.servers` конфигурационного файла):

```json
{
  "mcp": {
    "servers": {
      "platform-help": {
        "type": "remote",
        "url": "http://localhost:8000/mcp"
      }
    }
  }
}
```

Для `docker compose` замените порт на `43432`.

## Готовые данные

Собранные база, sidecar и тома версий лежат в
[Releases](https://github.com/grevinden/platform-help/releases) — тег
`data-<новейшая версия>`. Файлы больше 1,9 GiB разрезаны на части `*.part-00`,
`part-01`, … (лимит GitHub на ассет — 2 GiB); `SHA256SUMS.txt` покрывает и
части, и собранный архив.

| Файл | Что внутри | Куда класть |
|---|---|---|
| `platform-help-db.tar.zst` | SurrealDB: карточки, рёбра, плотные векторы | `PLATFORM_HELP_DB` (`/data/db`) |
| `platform-help-sidecar.tar.zst` | ColBERT FP16 и разреженные векторы | `PLATFORM_HELP_SIDECAR` (`/data/sidecar`) |
| `platform-help-data-<версия>.tar.zst` | корпус версии и `embeddings.db` со всеми её векторами | `data/containers/<версия>` |

```sh
cat platform-help-sidecar.tar.zst.part-* > platform-help-sidecar.tar.zst
sha256sum -c SHA256SUMS.txt
tar --zstd -xf platform-help-sidecar.tar.zst
```

Томов достаточно, чтобы собрать любой набор версий без сервиса эмбеддингов:

```sh
platform-help build --offline \
  --data data/containers/8.3.10.2772 \
  --data data/containers/8.3.18.1959 \
  --db data/db --sidecar data/sidecar
```

## Версии и теги

| Платформа | Данные (Release) | Образ (ghcr) |
|---|---|---|
| 8.3.10.2772, 8.3.18.1959, 8.3.27.2490 | `data-8.3.27.2490` | `platform-help:8.3.27.2490` (и UX-теги `-ux8`…`-ux25`) |
| том одной версии | `platform-help-data-<версия>` | `platform-help-data:<версия>` |

Актуальный срез версии-в-образе: `help://versions` живого сервера.

## Конфигурация

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `PLATFORM_HELP_DB` | `/data/db` | каталог SurrealDB |
| `PLATFORM_HELP_SIDECAR` | `/data/sidecar` | ColBERT + sparse sidecar |
| `PLATFORM_HELP_EMBED_URL` | `http://192.168.1.99:60174` | сервис эмбеддингов и реранка |
| `PORT` | `8000` | порт streamable HTTP |

Флаги `serve`/`build` (`--db`, `--sidecar`, `--embed-url`, `--rerank-pool`,
`--feedback-path`) перекрывают переменные окружения.

Если сервис эмбеддингов недоступен, поиск продолжает работать на точном и
полнотекстовом каналах; плотный, sparse, ColBERT и реранк отключаются с
предупреждением в логе.

Дальше: [как пользоваться](usage.md) · [сборка и публикация](build.md) ·
[архитектура](architecture.md).
