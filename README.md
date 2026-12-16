# platform-help

Справка платформы 1С:Предприятие 8 как **граф объектов** с гибридным поиском и
MCP-сервером. В одной базе лежат несколько версий платформы; каждый ответ
инструмента сразу показывает, что и в какой версии есть, а что изменилось.

Нет UI и нет ручного выбора версии: один вызов `object` возвращает сигнатуру,
параметры, типы, членов владельца, примеры, «см. также» и историю объекта по
всем загруженным версиям.

Полная справка по поставке — [RELEASE.md](RELEASE.md) (зачем это нужно,
установка, использование, добавление версий); она же публикуется как описание
GitHub Release.

## Что внутри

* **Корпус.** Архивы `shcntx_ru.hbk` / `shlang_ru.hbk` распаковываются
  вендорным `html-parser` из [bsl-analyzer](https://github.com/itrous/bsl-analyzer)
  (MIT). Пакетный валидатор bsl-analyzer не используется: он отказывает старым
  версиям справки из-за курируемых оверлеев, а сырой экстрактор принимает все
  архивы. На 8.3.27.2490 его вывод побайтово совпадает с опубликованным
  `platform_data.json`.
* **Граф.** Типы, методы, свойства, конструкторы, глобальные функции, примеры;
  10 видов рёбер (`has_method`, `returns_type`, `param_type`, `see_also`,
  `example_of`, `version_of`, …). Каждое ребро хранит человекочитаемый текст,
  направление, вес и провенанс (`field` / `prose` / `derived`).
* **Тексты статей.** Карточка типа несёт описание, примечания, примеры кода и
  «см. также» из статьи справки, а не только имя и список членов. Примеры
  становятся отдельными карточками (`example_of`), поэтому описательный запрос
  находит сам тип, а не соседний метод с подходящим словом в названии.
* **Версии.** Идентичная карточка хранится один раз, `versions` перечисляет все
  версии, где она такая же. Разные состояния одного объекта связаны ребром
  `version_of` (`from_version`, `to_version`, `changed`, `fields`, `similarity`).
  Переименование — это одно состояние с алиасом (`aka`), а не два объекта.
* **Поиск.** Точное имя → полнотекстовые индексы (`text_ru`, `ident`, `words`,
  `trigram`, `syntax`, `code`) → плотные векторы HNSW + DISKANN → разреженные
  векторы bge-m3 → ColBERT MaxSim → реранк bge-reranker-v2-m3 (пул 200,
  настраивается `--rerank-pool`). Кандидаты сливаются RRF с весами каналов,
  затем применяется графовый буст.
* **Хранилище.** SurrealDB embedded (`surrealkv://`), ColBERT FP16 и sparse
  CSR — в бинарном sidecar рядом с базой. Никакого внешнего сервера БД.

## Образ

```sh
docker run --rm -p 8000:8000 ghcr.io/grevinden/platform-help:8.3.27.2490
```

MCP (streamable HTTP) — `http://localhost:8000/mcp`. Версии в теге — новейшая
версия платформы в базе; в образе лежат все версии, перечисленные в
`help://versions`.

stdio для клиента, который сам запускает процесс:

```sh
docker run --rm -i ghcr.io/grevinden/platform-help:8.3.27.2490 stdio
```

Пример конфигурации клиента (streamable HTTP):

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

## Готовые данные

Собранные база, sidecar и тома данных лежат в
[Releases](https://github.com/grevinden/platform-help/releases) — тег
`data-<новейшая версия>`. Файлы больше 1,9 GiB разрезаны на части, рядом
`SHA256SUMS.txt`.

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

## Инструменты

| Инструмент | Что делает |
|---|---|
| `search(query, limit=8, version=None, kind=None)` | Гибридный поиск; ответ сгруппирован по объектам, у каждого — `versions`, `states`, `changed`. |
| `object(name, version=None)` | Всё окружение объекта: сигнатура, параметры, типы, члены, примеры, связи, история. Имя можно писать как `РегистрНакопления.Остатки`. |
| `graph(mode, …)` | `neighbors` — соседи, `similar` — семантически близкие, `path` — путь между объектами, `edges` — поиск по тексту связей. |
| `sql(query)` | Read-only SurrealQL к `card`, `manifest`, `synonym`, `relation_meta` и таблицам связей; `SELECT DISTINCT version FROM manifest` поддерживается программно. |

Ресурсы: `help://stats`, `help://versions`, `help://schema`, `help://relations`.

Пример: «какие методы возвращают таблицу значений» — это `graph(mode="edges",
query="возвращает таблицу значений")`, а не полнотекстовый поиск по карточкам:
ответом будут сами рёбра с типом результата.

`graph(mode="edges")` возвращает `score` (0..1, относительно лучшего ребра запроса)
и `score_raw` (исходное значение движка). Рёбра дедуплируются по кортежу
`(relation, canonical_id(in), canonical_id(out), первые 120 символов text)`,
поэтому состояния одного объекта не дают дублей; `relations_scanned` показывает,
какие таблицы связей были просмотрены. Повторные вызовы `edges` и `object`
обслуживаются из кэша; имена параметризованных членов восстанавливаются и в
`graph`, а не только в `object`. Скалярные аргументы (`query`, `name`, `limit`,
`relation`) принимают строки/числа/null; список или объект даёт русскую
структурированную ошибку.

`version` — необязательный фильтр одной версии (`8.3.27.2490`). Без него поиск
идёт по всем версиям, а `object` берёт состояние из новейшей. Неизвестная версия
отвергается сразу: в `search` возвращаются `available_versions` и перечень
доступных версий в `hint`, без дорогого векторного поиска.

Для кириллических имён полей и псевдонимов в SurrealQL используйте backticks
(`Имя`) или ASCII-псевдоним (`AS total`); при синтаксической ошибке `sql`
сообщает это явно в `hint` и `error_ru`.

## Сборка базы из архивов

Вход — корневой каталог с подкаталогами версий:

```
/hbk/8.3.10.2772/shcntx_ru.hbk
/hbk/8.3.10.2772/shlang_ru.hbk
/hbk/8.3.18.1959/shcntx_ru.hbk
/hbk/8.3.18.1959/shlang_ru.hbk
/hbk/8.3.27.2490/shcntx_ru.hbk
/hbk/8.3.27.2490/shlang_ru.hbk
```

```sh
# локально
platform-help build --hbk-root /hbk --db data/db --sidecar data/sidecar

# или в контейнере
docker run --rm -v /hbk:/hbk -v "$PWD/data:/data" \
  ghcr.io/grevinden/platform-help:8.3.27.2490 build --hbk-root /hbk
```

Готовые корпуса лежат в репозитории: `corpora/<версия>/platform_data.json.gz`
и `manifest.json` (все три версии — 3,9 МБ). Тогда архивы `.hbk` не нужны:
распаковка пропускается, а sha256 каждого корпуса сверяется с манифестом по
распакованным данным.

```sh
platform-help build --reuse-corpora --corpus-root corpora \
  --db data/db --sidecar data/sidecar
```

Граф и индексы строятся заново, но эмбеддинги можно не пересчитывать.
Готовые векторы живут в пер-версионных **томах данных**:

```
data/containers/<версия>/corpora/<версия>/platform_data.json.gz
data/containers/<версия>/corpora/<версия>/manifest.json
data/containers/<версия>/embeddings.db
data/containers/<версия>/manifest.json
```

`embeddings.db` — SQLite «ключ → вектор». Каждый вектор лежит под двумя
ключами: `canonical_id` + digest состояния объекта и sha256 текста, который
эмбеддился. Совпавший текст или неизменённое состояние переиспользуют вектор;
новыми считаются только появившиеся и изменённые фрагменты. Хранилище
дедуплицирует blob-ы: два ключа одного вектора занимают одно место.

```sh
# нарезать готовую базу на тома (копирование, без эмбеддингов)
platform-help pack --db data/db --sidecar data/sidecar \
  --corpora corpora --out data/containers

# собрать базу из томов без обращения к сервису
platform-help build --offline \
  --data data/containers/8.3.10.2772 \
  --data data/containers/8.3.18.1959 \
  --data data/containers/8.3.27.2490 \
  --db data/db --sidecar data/sidecar
```

`--offline` превращает промах кэша в ошибку, `--cache FILE` подключает
отдельный файл кэша только для чтения, `--cache-out FILE` дописывает новые
векторы. Сборка из томов даёт побайтово те же ColBERT и sparse, те же плотные
векторы и те же результаты поиска, что и исходная база.

Эмбеддинги считает bge-m3 (`dense 1024 + sparse + ColBERT`, реранк
bge-reranker-v2-m3). Адрес задаётся `--embed-url` (по умолчанию
`http://192.168.1.99:60174`). Сборка трёх версий с нуля занимает около 80
минут; сборка из готовых томов — минуты и не требует сервиса.

## Качество поиска

`eval` прогоняет золотой набор вопросов разработчика (`src/platform_help/golden.json`) и
считает MRR@k, hit@1/5/k, nDCG@k и латентность. Отчёт печатается JSON-ом;
`--output` сохраняет его в файл, `--fail-under-mrr` возвращает код 1 при
просадке метрики (годится для CI).

```sh
platform-help eval --db data/db --sidecar data/sidecar --limit 10
```

В наборе — точные имена, разбитые на слова, английские имена, описания,
опечатки, переименования (`aka`) и формы вызова. У записей есть теги, поэтому
отчёт показывает качество по категориям, а не только среднее.

Отдельно лежит `src/platform_help/blind.json` — слепой набор: вопросы, ответы
на которые дал 1С:Напарник по документации платформы, а не по памяти, и которые
были зафиксированы до первого прогона по нашей выдаче. Его нельзя подогнать под
каналы поиска, поэтому он показывает, годится ли справка как источник ответа
для модели, которая темы не знает:

```sh
platform-help eval --db data/db --sidecar data/sidecar \
  --golden src/platform_help/blind.json
```

## Сборка образа

Сначала публикуются тома данных — по одному образу `FROM scratch` на версию:

```sh
docker build -f Dockerfile.data \
  -t ghcr.io/grevinden/platform-help-data:8.3.10.2772 \
  data/containers/8.3.10.2772
```

В образе нет ни shell, ни Python: только `/data` с корпусом и
`embeddings.db`. Итоговый образ копирует тома в стадии сборки и собирает базу
с `--offline`, поэтому сервис эмбеддингов не нужен:

```sh
docker build -t ghcr.io/grevinden/platform-help:8.3.27.2490 .
```

Стадии основного Dockerfile: `extractor` собирает `html-parser`,
`python-deps` ставит пакет, `base` — код без данных (её собирает CI:
`docker build --target base .`), `image` (по умолчанию) копирует тома данных,
собирает из них `/data/db` + `/data/sidecar` и удаляет тома. Версии томов
задаются `--build-arg DATA_VERSION_1=…` (и `_2`, `_3`), реестр —
`DATA_IMAGE`.

## Конфигурация

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `PLATFORM_HELP_DB` | `/data/db` | каталог SurrealDB |
| `PLATFORM_HELP_SIDECAR` | `/data/sidecar` | ColBERT + sparse sidecar |
| `PLATFORM_HELP_EMBED_URL` | `http://192.168.1.99:60174` | сервис эмбеддингов и реранка |
| `PORT` | `8000` | порт streamable HTTP |

Если сервис эмбеддингов недоступен, поиск продолжает работать на точном и
полнотекстовом каналах; плотный, sparse, ColBERT и реранк отключаются с
предупреждением в логе.

## Разработка

```sh
python -m venv .venv && .venv/bin/pip install -e . --group dev
.venv/bin/python -m pytest -q
.venv/bin/ruff check src tests
```

## Лицензии

Код — MIT (`LICENSE`). `vendor/html-parser` — MIT, bsl-analyzer
(`vendor/html-parser/LICENSE-MIT`). Тексты справки принадлежат ООО «1С-Софт»,
см. `NOTICE`. Проект не связан с 1С и не одобрен ею.
