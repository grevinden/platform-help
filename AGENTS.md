# AGENTS.md

## Что это за репозиторий

- Репозиторий — `platform-help`: справка платформы 1С:Предприятие 8 как граф объектов + гибридный поиск + MCP-сервер.
- Python-пакет лежит в `src/platform_help`, CLI — `platform-help`.
- В OpenCode этот же сервис может быть подключён под именем `1c-help-rag`; имя проекта и имя MCP-подключения могут различаться.
- Поверхность MCP намеренно маленькая: `search`, `object`, `graph`, read-only `sql`.
- Ресурсы сервера: `help://stats`, `help://versions`, `help://schema`, `help://relations`.

## Быстрые проверки

```sh
python -m venv .venv && .venv/bin/pip install -e . --group dev
.venv/bin/ruff check src tests
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tests/test_sql_guard.py -q
```

- CI проверяет только `ruff check src tests` и `pytest -q`.
- pytest работает без установки пакета: `pyproject.toml` добавляет `pythonpath = ["src"]`.
- `ruff` использует line-length 100, но `E501` отключён намеренно: длинные SurrealQL и schema-строки допустимы.
- `.opencode/` игнорируется git; локальные MCP-endpoint’ы не должны попадать в трекаемые файлы.

## Опасно

- `platform-help build` **удаляет** каталоги `--db` и `--sidecar` и собирает их заново.
- Не запускай `build` на `data/db`, `/data/db` или compose-томе без явного запроса.
- Полная сборка из `.hbk` требует вендорный `html-parser`, все версии и сервис эмбеддингов; на 3 версии это долго.
- Для быстрой проверки используй изолированные пути и готовые данные:
  - из трекаемых корпусов:
    `platform-help build --reuse-corpora --corpus-root corpora --db /tmp/platform-help/db --sidecar /tmp/platform-help/sidecar`;
  - из томов данных:
    `platform-help build --offline --data <version-dir> --db /tmp/... --sidecar /tmp/...`.
- Векторы и sidecar нельзя коммитить; в git лежат только маленькие корпуса `corpora/<version>/platform_data.json.gz`.

## Как работать с MCP как агент

- Для неизвестной темы сначала `search(query, limit, version, kind)`.
  - `kind`: `type`, `method`, `property`, `constructor`, `global_function`, `example`.
  - Ответ сгруппирован по `canonical_id`; смотри `score`, `sources`, `versions`, `states`, `changed`.
  - Высокие `exact`, `synonym`, `title` означают совпадение по имени; высокие `dense`/`colbert`/`rerank` — смысловое совпадение.
- `object(name)` ближе к точному поиску, чем `search`.
  - Передавай точное имя карточки или путь `Тип.Метод`.
  - Можно передавать также `card:...` record-ID и canonical_id из результатов `search()/object()`.
  - Если путь не найден, ответ содержит `suggestions`/`hint`; для `Тип.Метод` дополнительно возвращаются `parent_found` и `member_suggestions` (когда тип найден).
  - Часть после точки должна быть точным именем члена: для `search("ТаблицаЗначений.Копировать")` справка подсказывает `Скопировать`.
- `graph` — основной способ для связей.
  - `neighbors` — связи объекта.
  - `similar` — семантически близкие объекты.
  - `path` — путь между `source` и `target`.
  - `edges` — полнотекстовый поиск по текстовому полю связей.
  - Для name/source/target принимаются те же ID, что возвращает `search()/object()`.
  - Если `edges` вернул пусто, смотри `hint`/`relations_scanned`/`warning`: уточни формулировку, добавь `relation` или используй `neighbors`/`sql`.
- Relation-таблицы графа:
  `has_method`, `has_property`, `has_ctor`, `param_type`, `returns_type`,
  `property_type`, `iter_element`, `see_also`, `example_of`, `version_of`.
- Для схемы и смысла связей используй `help://schema` и `help://relations`.
  Если клиент не показывает MCP-ресурсы, спрашивай их через `sql`:
  `SELECT * FROM relation_meta ORDER BY label`.

## SQL guard

- Read-only проверка находится в `src/platform_help/search.py` (`ensure_read_only`).
- Разрешён один оператор, начинающийся с `SELECT`, `INFO`, `SHOW` или `RETURN`.
- Строки и комментарии вырезаются перед поиском запрещённых слов.
- Запрещены мутации, многооператорные скрипты, `http::` и `surreal::`.
- Полезные безопасные запросы:
  - `SELECT name, kind, version FROM card WHERE kind = 'method' LIMIT 5`;
  - `SELECT * FROM relation_meta ORDER BY label`;
  - `SELECT DISTINCT version FROM manifest` (программный шим) или `SELECT platform_version, versions FROM manifest LIMIT 1`; `INFO FOR DB` для диагностики.

## Ключевые quirks хранения и поиска

- SurrealDB embedded (`surrealkv://`); ColBERT FP16 и sparse-векторы живут в sidecar, а не в SQL-таблицах.
- Рёбра — 10 отдельных relation-таблиц, не универсальная таблица `edge`.
- Для `card` чаще всего нужны поля:
  `kind`, `name`, `english_name`, `aka`, `type_name`, `type_english`, `parent_id`,
  `syntax`, `description`, `params`, `returns`, `property_types`,
  `iter_element_types`, `contexts`, `min_version`, `versions`, `canonical_id`,
  `keys`, `search_text`.
- Триграммный поиск требует отдельного поля `keys_trigram`: на одном поле несколько FULLTEXT-индексов работают нестабильно/непредсказуемо в SurrealDB.
- Не используй SurrealDB `ascii`-фильтр для русских имён: он транслитерирует кириллицу.
- У рёбер есть `evidence`: `field`, `prose`, `derived`; `text`, `weight`, `version`, `versions[]`.
- Мультиверсионность:
  - `card.version` — первая версия состояния;
  - `card.versions[]` — все версии, где состояние идентично;
  - `canonical_id` — версия-независимая личность;
  - переименование остаётся одной личностью через `aka`, изменения связываются `version_of`.

## Качество поиска

- Поиск — многоступенчатый гибрид: точные имена, FTS-каналы, dense HNSW/DISKANN, sparse bge-m3, ColBERT, графовый буст, cross-encoder rerank.
- Пул реранка по умолчанию 200; у `serve` и `eval` есть `--rerank-pool`.
- Без сервиса эмбеддингов поиск должен деградировать к лексическим каналам, а не падать.
- Unit-тесты не проверяют качество на полной базе; для метрик нужен собранный `db` + `sidecar`.
- Проверка качества:
  - `platform-help eval --db data/db --sidecar data/sidecar --limit 10`;
  - `platform-help eval --db data/db --sidecar data/sidecar --golden src/platform_help/blind.json`.
- `scripts/compare-builds.py` сравнивает сборки по состояниям и векторам, а не по байтам файлов.

## Парадигма сервиса

Этот сервис должен быть не «поиском по тексту справки», а машиночитаемой справочной средой для агента.

1. **Мало инструментов, но каждый ответ плотный.**
   Уже есть: `search`, `object`, `graph`, `sql`. Это правильно: агент сам составляет маршрут вместо десятков мелких endpoint’ов.

2. **Объект, а не страница, — единица ответа.**
   Уже есть: `object` возвращает карточку, владельца, членов, типы, примеры, see_also и историю версий одним вызовом.

3. **Версии платформы — часть смысла.**
   Уже есть: `versions`, `states`, `changed`, `canonical_id`, `version_of`, алиасы `aka`. Агент должен видеть не «одну справку», а где объект появился, изменился или переименован.

4. **Имя — личность, а не текст.**
   Уже есть: одинаковые карточки хранятся один раз, переименования живут в одной личности, перегрузки конструкторов различаются арностью.

5. **Граф — источник ответов, а не визуальная метафора.**
   Уже есть: typed relation-таблицы, человекочитаемый текст рёбер, provenance, смысл связей в `relation_meta`.

6. **Ответ должен быть объяснимым.**
   Уже есть: `search` возвращает `score` и каналы `sources`, показывая, почему объект поднят выше.

7. **Ошибки должны учить агента правильному запросу.**
   Уже есть: `search` и `object` могут вернуть `suggestions`. Куда развивать: те же объяснения нужны для `graph`, пустых фильтров и недоступного embedding-сервиса.

8. **Сервис должен быть самодокументируемым.**
   Уже есть: MCP-ресурсы `help://schema`, `help://relations`, `help://versions`, `help://stats`. Куда развивать: если клиент не показывает resources, дать эквивалентный инструмент `meta` или расширять пустые ответы подсказками, какие метаданные запросить.

9. **Безопасность и воспроизводимость — по умолчанию.**
   Уже есть: read-only SQL guard, деградация без embedding-сервиса, офлайн-сборка из томов. Куда следить: `build` остаётся разрушительным, поэтому он должен явно различать temporary и production paths.

10. **Будущие улучшения, не ломающие парадигму.**
   - `object` должен принимать точные `canonical_id`/record-ID из выдачи `search`.
   - `graph(mode="edges")` должен при пустом результате показывать, какие каналы работали, какие relation-таблицы просмотрены и какие похожие формулировки могут сработать.
   - Пути `Тип.Метод` должны лучше различать «нет объекта», «неверная форма имени», «есть алиас» и «нужен другой язык имени».
   - MCP-инструменты должны оставаться стабильными по схеме: меньше «сырых JSON-объектов», больше предсказуемых полей и причин пустого ответа.

## Где документировать изменения

- `.github/README.md` — лендинг GitHub (по правилам GitHub приоритетнее
  корневого README.md): краткий старт, ссылки на docs/.
- `README.md` — подробный документ: описание, прод-развёртывание и схема деплоя A
  (прод тянет готовый образ; полный собирается локально мейнтейнером и пушится),
  инструменты, структура репозитория.
- `docs/install.md` / `docs/usage.md` — установка и использование MCP.
- `docs/architecture.md` — архитектура для пользователя; `docs/build.md` — сборка базы,
  образов и публикация данных.
- `docs/PLAN.md` — принятые решения и измеренные факты (§1–7).
- `docs/changelog.md` — единый changelog ux8–ux25 (ранее — RELEASE).
- `docs/audit/analyze.md` — внешний аудит; `docs/audit/plan-log.md` — журнал раундов (§8–31).
