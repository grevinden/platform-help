# platform-help

Справка платформы 1С:Предприятие 8 как **граф объектов** с гибридным поиском и
MCP-сервером. В одной базе лежат несколько версий платформы; каждый ответ
инструмента сразу показывает, что и в какой версии есть, а что изменилось.
Нет UI и нет ручного выбора версии: один вызов `object` возвращает сигнатуру,
параметры, типы, членов владельца, примеры, «см. также» и историю объекта по
всем загруженным версиям. Краткая витрина для GitHub — [`.github/README.md`](.github/README.md),
здесь — подробный документ.

## Почему граф, а не текст справки

* **Один объект целиком.** `object` отдаёт сигнатуру, параметры, типы, членов
  владельца, примеры, «см. также» и историю по версиям — не кусок страницы.
* **Тексты статей внутри карточки.** Тип несёт описание, примечания, примеры и
  see_also из статьи; примеры — отдельные карточки (`example_of`), поиск
  находит тип по смыслу, а не только по имени.
* **Настоящая мультиверсионность.** Идентичная карточка хранится один раз с
  `versions[]`; состояния связаны рёбрами `version_of`; переименование — алиас
  `aka` в одной личности (`canonical_id`).
* **Качество проверено.** Golden-набор: MRR@10 0.8718; слепой набор (вопросы
  1С:Напарника, зафиксирован до прогона): hit@10 1.0 при пуле реранка 200.
* **Воспроизводимость без сервиса.** Тома версий содержат все векторы; сборка
  из них (`--offline`) даёт идентичный результат.
* **Локально и без внешней БД.** SurrealDB embedded + бинарный sidecar;
  MCP на официальном SDK (streamable HTTP и stdio).

## Что внутри

* **Корпус.** Архивы `shcntx_ru.hbk`/`shlang_ru.hbk` распаковывает вендорный
  `html-parser` из [bsl-analyzer](https://github.com/itrous/bsl-analyzer) (MIT);
  на 8.3.27.2490 вывод побайтово совпадает с опубликованным `platform_data.json`.
* **Граф.** Типы, методы, свойства, конструкторы, глобальные функции, примеры;
  10 видов рёбер, каждое с человекочитаемым текстом, направлением, весом и
  провенансом (`field`/`prose`/`derived`).
* **Хранилище.** SurrealDB embedded (`surrealkv://`), ColBERT FP16 и sparse CSR
  в sidecar рядом с базой.
* **Поиск.** Точное имя → 6 полнотекстовых каналов → dense HNSW/DISKANN →
  sparse bge-m3 → ColBERT MaxSim → реранк bge-reranker-v2-m3; слияние RRF +
  графовый буст.
* **MCP-слой.** `search`, `object`, `graph`, read-only `sql`,
  `feedback`/`feedback_list`, ресурсы `help://*`.

## Прод-развёртывание

Схема деплоя A: прод **тянет готовый образ из ghcr**, сборка на машине
пользователя не производится. `compose.yaml` использует
`image: ghcr.io/grevinden/platform-help:latest`. Репозиторий и образ
**публичны — pull не требует ключей и логина**.

Предварительно нужна **запущенная служба расчёта векторов** (эмбеддинги +
реранк) — [onesmcp-embeddings](https://github.com/grevinden/onesmcp-embeddings);
её адрес задаётся переменной `PLATFORM_HELP_EMBED_URL` (по умолчанию
`http://192.168.1.99:60174`), свободного места — ~70 ГБ. Одна команда
(без клонирования):

```sh
docker compose -p platform-help -f <(curl -fsSL https://raw.githubusercontent.com/grevinden/platform-help/main/compose.yaml) up -d
```

MCP (streamable HTTP) — `http://localhost:43432/mcp`. Пиннинг версии —
заменить `latest` на тег (`8.3.27.2490-ux25`). stdio:
`docker run -i ghcr.io/grevinden/platform-help:latest stdio`.

Локальные альтернативы (pip + готовые данные релиза, сборка из томов) —
[docs/install.md](docs/install.md). Публикация образов (локальная сборка полного
образа мейнтейнером + push) — [docs/build.md](docs/build.md#схема-деплоя-a).

### Подключение MCP

```json
{
  "mcp": {
    "servers": {
      "platform-help": { "type": "remote", "url": "http://localhost:43432/mcp" }
    }
  }
}
```

## Инструменты MCP

| Инструмент | Что делает |
|---|---|
| `search(query, limit=8, version=None, kind=None)` | Гибридный поиск; ответ сгруппирован по объектам, у каждого `versions`, `states`, `changed`. |
| `object(name, version=None)` | Всё окружение объекта: сигнатура, параметры, типы, члены, примеры, связи, история. Имя можно `РегистрНакопления.Остатки`. |
| `graph(mode, …)` | `neighbors`, `similar`, `path`, `edges` (поиск по тексту связей). |
| `sql(query)` | Read-only SurrealQL к `card`, `manifest`, `synonym`, `relation_meta` и таблицам связей. |
| `feedback` / `feedback_list` | Отзывы разработчикам (append-only, dedup) и просмотр последних. |

Ресурсы: `help://stats`, `help://versions`, `help://schema`, `help://relations`.

UX-контракт кратко (полностью — [docs/usage.md](docs/usage.md)):

* `took_ms` — непересекающиеся фазы `embedding`/`collect`/`rerank`/`overhead`;
  `score` сравним только внутри одного ответа, пороги берите по
  `rank`/`sources.rerank`.
* `score = 1.0` — только затребованное имя (exact/aka/synonym); семантические
  ответы не превышают 0.99, порядок `rank` и `score` совпадает.
* `low_confidence` сопровождается `confidence_signals` (`gibberish`,
  `weak_answer`, `context_mismatch`, …); маски дат — не мусор.
* Карточки `БиблиотекаКартинок` помечены `picture_library=true` и понижаются
  вне запроса про картинки.
* На слабых/пустых ответах `search` возвращает `feedback_hint` с примером
  вызова `feedback`.

## Качество поиска

```sh
platform-help eval --db data/db --sidecar data/sidecar --limit 10
platform-help eval --db data/db --sidecar data/sidecar \
  --golden src/platform_help/blind.json
```

| Набор | Результат |
|---|---|
| Golden (39 запросов с тегами) | MRR@10 0.8718, hit@1 0.8718 |
| Слепой (17 вопросов 1С:Напарника) | MRR@10 0.7917, hit@5 0.9412, hit@10 1.0 (пул 200) |

## Версии и данные

| Что | Где |
|---|---|
| Образ MCP-сервера со всеми версиями | `ghcr.io/grevinden/platform-help:latest` (пиннинг: `8.3.27.2490-ux25`) |
| В базе | 8.3.10.2772, 8.3.18.1959, 8.3.27.2490 (`help://versions`) |
| Готовые база/sidecar/тома версий | [Releases](https://github.com/grevinden/platform-help/releases), тег `data-8.3.27.2490` (части до 1,9 GiB + `SHA256SUMS.txt`) |
| Том данных одной версии | `ghcr.io/grevinden/platform-help-data:<версия>` |

## Конфигурация

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `PLATFORM_HELP_DB` | `/data/db` | каталог SurrealDB |
| `PLATFORM_HELP_SIDECAR` | `/data/sidecar` | ColBERT + sparse sidecar |
| `PLATFORM_HELP_EMBED_URL` | `http://192.168.1.99:60174` | сервис эмбеддингов и реранка |
| `PORT` | `8000` | порт streamable HTTP |

Без сервиса эмбеддингов поиск работает на точном и полнотекстовом каналах
(деградация с предупреждением в логе, не ошибка).

## Сборка и релизный конвейер (кратко)

* База из `.hbk`: `platform-help build --hbk-root /hbk --db … --sidecar …`
  (~80 мин, нужен сервис эмбеддингов); из корпусов репозитория —
  `--reuse-corpora --corpus-root corpora`; из томов без сервиса —
  `--offline --data data/containers/<версия> …` (минуты).
* Образ: стадии `extractor` → `python-deps` → `base` (код без данных, её
  собирает CI) → `image` (офлайн-слияние data-образов).
* Схема деплоя A: полный образ (~68 ГБ) собирается **локально мейнтейнером** и
  пушится в ghcr (`uxNN` + `latest`); GitHub CI полный образ не собирает
  (не помещается на диск раннера) — только `ruff`, `pytest` и стадию `base`.
  Подробности — [docs/build.md](docs/build.md#схема-деплоя-a).

## Структура репозитория

```
.github/README.md    — лендинг GitHub (приоритетнее корневого по правилам GitHub)
README.md            — этот документ
compose.yaml         — прод-развёртывание готового образа из ghcr (image:, без build)
Dockerfile           — стадии base/image
docker/              — Dockerfile.data (тома данных FROM scratch), entrypoint.sh
src/platform_help/   — пакет: сборка, граф, поиск, MCP; golden.json, blind.json
tests/               — тесты (674)
corpora/<версия>/    — готовые корпуса (build --reuse-corpora)
vendor/html-parser/  — вендорный экстрактор .hbk (MIT)
scripts/             — compare-builds.py, publish-data.sh
docs/                — install, usage, architecture, build, changelog, PLAN, audit/
data/                — gitignored: db, sidecar, containers, feedback.jsonl
```

## Документация

| Документ | О чём |
|---|---|
| [docs/install.md](docs/install.md) | Прод-развёртывание и локальные способы, данные, конфигурация |
| [docs/usage.md](docs/usage.md) | Инструменты, UX-контракт, проверка качества, добавление версии |
| [docs/architecture.md](docs/architecture.md) | Граф, гибридный поиск, мультиверсионность, качество, лицензии |
| [docs/build.md](docs/build.md) | Схема деплоя A, сборка базы/образов, публикация данных |
| [docs/changelog.md](docs/changelog.md) | Единый changelog ux8–ux25 |
| [docs/PLAN.md](docs/PLAN.md) | Принятые решения и измеренные факты (§1–7) |
| [docs/audit/analyze.md](docs/audit/analyze.md) | Внешняя статическая аналитика |
| [docs/audit/plan-log.md](docs/audit/plan-log.md) | Журнал раундов аудита (§8–31) |

## Разработка

```sh
python -m venv .venv && .venv/bin/pip install -e . --group dev
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests
```

## Лицензии

Код — MIT (`LICENSE`), `vendor/html-parser` — MIT. Тексты справки принадлежат
ООО «1С-Софт» (`NOTICE`). Проект не связан с 1С и не одобрен ею.