# platform-help

Справка платформы 1С:Предприятие 8 как **граф объектов** с гибридным поиском и
MCP-сервером. В одной базе лежат несколько версий платформы; каждый ответ
инструмента сразу показывает, что и в какой версии есть, а что изменилось.

Нет UI и нет ручного выбора версии: один вызов `object` возвращает сигнатуру,
параметры, типы, членов владельца, примеры, «см. также» и историю объекта по
всем загруженным версиям.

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
* **Версии.** Идентичная карточка хранится один раз, `versions` перечисляет все
  версии, где она такая же. Разные состояния одного объекта связаны ребром
  `version_of` (`from_version`, `to_version`, `changed`, `fields`, `similarity`).
  Переименование — это одно состояние с алиасом (`aka`), а не два объекта.
* **Поиск.** Точное имя → полнотекстовые индексы (`text_ru`, `ident`, `words`,
  `trigram`, `syntax`, `code`) → плотные векторы HNSW + DISKANN → разреженные
  векторы bge-m3 → ColBERT MaxSim → реранк bge-reranker-v2-m3. Кандидаты
  сливаются RRF с весами каналов, затем применяется графовый буст.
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

## Инструменты

| Инструмент | Что делает |
|---|---|
| `search(query, limit=8, version=None, kind=None)` | Гибридный поиск; ответ сгруппирован по объектам, у каждого — `versions`, `states`, `changed`. |
| `object(name, version=None)` | Всё окружение объекта: сигнатура, параметры, типы, члены, примеры, связи, история. Имя можно писать как `РегистрНакопления.Остатки`. |
| `graph(mode, …)` | `neighbors` — соседи, `similar` — семантически близкие, `path` — путь между объектами, `edges` — поиск по тексту связей. |
| `sql(query)` | Read-only SurrealQL к `card`, `manifest`, `synonym`, `relation_meta` и таблицам связей. |

Ресурсы: `help://stats`, `help://versions`, `help://schema`, `help://relations`.

Пример: «какие методы возвращают таблицу значений» — это `graph(mode="edges",
query="возвращает таблицу значений")`, а не полнотекстовый поиск по карточкам:
ответом будут сами рёбра с типом результата.

`version` — необязательный фильтр одной версии (`8.3.27.2490`). Без него поиск
идёт по всем версиям, а `object` берёт состояние из новейшей.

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

Сборка всегда полная в части эмбеддингов: каталоги базы и sidecar удаляются,
все карточки и рёбра эмбеддятся, индексы строятся в конце. Никаких
инкрементальных импортов и кэшей эмбеддингов нет: неизменённые карточки
дедуплицируются уже в базе, а не между сборками.

Эмбеддинги считает bge-m3 (`dense 1024 + sparse + ColBERT`, реранк
bge-reranker-v2-m3). Адрес задаётся `--embed-url` (по умолчанию
`http://192.168.1.99:60174`). Сборка трёх версий занимает около 80 минут.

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

## Сборка образа

```sh
docker build -t platform-help:8.3.27.2490 .
```

Стадии: `extractor` собирает `html-parser`, `python-deps` ставит пакет,
`base` — код без данных (её собирает CI: `docker build --target base .`),
`image` (по умолчанию) добавляет `data/db` и `data/sidecar`. Исходные архивы
справки в репозиторий не входят (в нём только распарсенные корпуса), поэтому
финальную стадию собирают после `build`.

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
