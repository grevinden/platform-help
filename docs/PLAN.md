# platform-help: устройство и состояние

Документ фиксирует принятые решения и измеренные факты. Всё, что не проверено
запуском, помечено явно.

## 1. Цель и ограничения

- Вход: корневой каталог с подкаталогами версий, в каждом `shcntx_ru.hbk` +
  `shlang_ru.hbk`. Выход: MCP-сервер (streamable HTTP + stdio), без UI.
- Один вызов инструмента отдаёт всё окружение объекта: сигнатуру, параметры,
  типы, членов владельца, примеры, «см. также», историю по всем версиям.
- Мало инструментов, но каждый ответ мультиверсионный: «в 8.3.18 так, в 8.3.27
  иначе».
- Качество поиска — приоритет №1. Диск и RAM не ограничены; сборка локальная,
  всегда полная; готовый образ пушится и не пересобирается.
- Эмбеддинги — боевой сервис `http://192.168.1.99:60174` (bge-m3: dense 1024 +
  sparse + ColBERT; реранк bge-reranker-v2-m3). Останавливать его нельзя.
- Репозиторий публичный: `grevinden/platform-help`.

## 2. Измеренные факты

Корпус 8.3.27.2490 (`platform_data.json`, 24.8 МБ, sha256 `703eb085…0be00`):

| Раздел | В корпусе | После сборки графа |
|---|---|---|
| types | 2350 | 2467 |
| methods | 6671 | 6670 |
| properties | 13413 | 13386 |
| constructors | 444 | 444 |
| global_functions | 503 | 503 |
| examples | 1339 | 1339 |
| **карточек** | | **24809** |
| **рёбер** | | **62434** |

Три версии (8.3.10.2772, 8.3.18.1959, 8.3.27.2490) после слияния дают 44 194
состояния объектов и 126 487 рёбер, из них 18 313 `version_of`.

Ловушки данных, уже обработанные: HTML-сущности; примитивы и `Global context`
отсутствуют в `types` (создаются синтетически); перегрузки с разным синтаксисом;
дубли статей с разными английскими синонимами; `see_also` — проза (парсится);
свойство `Авто` типа `PredefinedDataUpdate` опубликовано в 8.3.18 дважды;
конструкторы с одинаковым `variant` и разной арностью; ошибочные английские имена
у членов (`AccessRightsExtensionLimitingRoles` у двух разных свойств).

Сервис эмбеддингов (замеры):

| Операция | Замер |
|---|---|
| `/encode_hybrid` | 237 текстов/с |
| `/encode_colbert` | ~5.4 текста/с на `max_length=512` |
| токенов ColBERT на карточку | 120.8 в среднем, 511 максимум |
| ColBERT FP16 sidecar | ~6.1 ГБ на 3 версии |
| `/rerank` | 96 кандидатов за 0.2 с |
| полная сборка трёх версий | ~80 мин |

SurrealDB 4.x (проверено в embedded): `ascii`-фильтр транслитерирует кириллицу —
не используется; `snowball(russian)`, `ngram(3,4)` работают; FTS по нескольким
полям в одном индексе невозможен; HNSW и DISKANN поднимаются; связи — только
через `RELATE`; `SCHEMAFULL` требует явных полей; `->?->?` обходит любые рёбра;
embedded-клиент работает только через `.execute()`.

Экстрактор: `html-parser` из bsl-analyzer (MIT), вендорен в
`vendor/html-parser`. Пакетный валидатор `bsl-analyzer platform-help package`
отказывает 8.3.10 и 8.3.18 из-за курируемых оверлеев, а сырой экстрактор
принимает все архивы и на 8.3.27.2490 даёт побайтово тот же JSON.

## 3. Схема и индексы

### 3.1 Карточки

`card` (`SCHEMAFULL`): `kind`, `name`, `english_name`, `aka`, `type_name`,
`type_english`, `parent_id`, `syntax`, `description`, `notes`, `params`,
`returns`, `property_types`, `iter_element_types`, `contexts`, `min_version`,
`is_readonly`, `variant`, `code`, `owner`, `keys`, `see_also`, `versions`,
`canonical_id`, `search_text`, `title_text`, `name_words`, `embedding`,
`title_embedding`, `sparse_indices`, `sparse_values`.

Лексические каналы (BM25, каждый — отдельный индекс):

1. `card_text` — `search_text`: описание, синтаксис, параметры, примечания,
   «см. также»; `lowercase, snowball(russian)`.
2. `card_keys_fts` — `keys`: русские и английские имена, пути `Тип.Метод`.
3. `card_words_fts` — `name_words`: русское CamelCase-имя, разбитое на слова.
4. `card_trigram_fts` — `keys_trigram` (склеенные ключи) с `ngram(3,4)`:
   частичные имена и опечатки. Отдельное поле обязательно: SurrealDB не
   выбирает ngram-индекс, если на одном поле два FULLTEXT-индекса — побеждает
   словарный, и частичный поиск молча перестаёт работать (проверено).
5. `card_syntax_fts` — `syntax`: поиск по форме вызова.
6. `card_code` — `code`: примеры.

Векторные каналы: `embedding` (HNSW + DISKANN), `title_embedding` (HNSW +
DISKANN) — короткий вектор имени не тонет в длинном тексте; sparse bge-m3 и
ColBERT — в sidecar (memmap FP16), потому что SQL-движок не умеет MaxSim.

### 3.2 Рёбра

10 relation-таблиц: `has_method`, `has_property`, `has_ctor`, `param_type`,
`returns_type`, `property_type`, `iter_element`, `see_also`, `example_of`,
`version_of`. У каждого ребра: `label`, `role`, `weight`, `evidence`
(`field`/`prose`/`derived`), `text`, `embedding` (HNSW), `version`,
`versions[]`, плюс специфичные поля (`param`, `position`, `optional`,
`declared`, `nullable`, `raw`, `target_kind`, `relation`, `resolved`,
`cross_version`, `target_version`, `from_version`, `to_version`, `changed`,
`fields`, `similarity`). Текст ребра индексируется FTS: запрос «какие методы
возвращают таблицу значений» находит сами связи, а не только карточки.

`relation_meta` — справочник смысла связей; `synonym` — пары
«сокращение/разговорное название → объект» и ru↔en из корпуса.

## 4. Мультиверсионность

- `card.version` — первая версия состояния, `card.versions[]` — все версии, где
  карточка идентична. Идентичная карточка хранится один раз.
- `canonical_id` — версия-независимая личность. Состояния одной личности
  связываются `version_of` с `from_version`, `to_version`, `changed`, `fields`
  (по `CHANGE_FIELDS`, включая `name`), `similarity`.
- Одна версия принадлежит ровно одному состоянию объекта. Если справка
  публикует старое и новое имя в одной версии, версию получает состояние с
  более поздним стартом, а старое имя уходит в `aka` и `keys`.
- Ошибочное общее английское имя у двух членов одного типа различается по
  русскому имени только тогда, когда **каждое** из имён подтверждено в другой
  версии. Если имя встречается лишь в этой версии — это переименование, общая
  личность сохраняется. После разделения карточка возвращается к
  English-keyed личности, если та однозначна в другой версии (так исправляется
  ошибка `english_name` в одной версии).
- `canonical_id` конструкторов включает арность: перегрузки с одинаковым
  `variant` — разные объекты.
- Рёбра дедуплицируются: `edge.version` — первая версия, `edge.versions[]` —
  все идентичные. Кросс-версионные `see_also` помечаются `cross_version=true` и
  `target_version`.

## 5. Конвейер запроса

1. `_exact` по `name`, `keys`, `english_name`.
2. FTS по шести лексическим каналам.
3. Dense HNSW по `embedding` и `title_embedding`; sparse по всему sidecar.
4. Поиск по рёбрам: dense и FTS по каждой relation-таблице, источник ребра
   становится кандидатом.
5. Взвешенный RRF (`exact 3.0`, `ident 2.0`, `words 1.6`, `text 1.2`,
   `syntax 0.9`, `trigram 0.5`, `code 0.5`, `dense/title/sparse/edges` 1.0–1.2).
6. ColBERT MaxSim по топ-150, смешивание 0.55 RRF + 0.45 late interaction.
7. Графовый буст: соседи топ-5 через `->?->?` получают +0.12 от веса сида.
8. Реранк `bge-reranker-v2-m3` по топ-40: 0.45 RRF + 0.55 cross-encoder.
9. Группировка по `canonical_id`: у результата `versions`, `states`, `changed`.
10. При недоступности сервиса эмбеддингов остаются точный и FTS-каналы;
    деградация без ошибки. Пустой результат — подсказки: сначала триграммы
    (`keys_trigram`), и только если они пусты — `similarity::fuzzy` по именам.

## 6. MCP

Четыре инструмента: `search`, `object`, `graph` (`neighbors`, `similar`, `path`,
`edges`), read-only `sql`. Ресурсы: `help://stats`, `help://versions`,
`help://schema`, `help://relations`. Транспорты: streamable HTTP `:8000/mcp` и
stdio. Ответы — компактный JSON; `object` отдаёт `object`, `owner`, `members`,
`types` (разрешённые типы результата/параметров/значения/элемента), `examples`,
`see_also`, `versions` (история с `name`, `aka`, `changed`).

## 7. Сборка и образ

`platform-help build` — полная пересборка: распаковка всех архивов, граф,
эмбеддинги, sidecar, вставка батчами, индексы в конце. Каталоги базы и sidecar
удаляются. Инкрементальных импортов и кэшей эмбеддингов нет.

Dockerfile: `extractor` (сборка `html-parser`), `python-deps` (пакет и
зависимости), `base` (код без данных; её собирает CI), `image` (по умолчанию:
`data/db` + `data/sidecar`). Архивы справки в репозиторий не входят.

## 8. Осталось

- [x] Золотой набор (`src/platform_help/golden.json`, 39 запросов с тегами) и команда
      `eval` (MRR@k, hit@1/5/k, nDCG@k, латентность, порог `--fail-under-mrr`).
      Числа на полной базе ещё не сняты.
- [ ] Замер латентности `search`/`object` на полной базе (после прогрева HNSW).
- [ ] Публикация репозитория и образа `ghcr.io/grevinden/platform-help`.
- [x] Вендоринг экстрактора, Dockerfile, README, LICENSE, NOTICE, CI.
- [x] Мультиверсионная идентичность, алиасы, кросс-версионные ссылки.
- [x] Гибридный поиск, sidecar, ColBERT, реранк, графовый буст.
- [x] MCP-сервер (4 инструмента, 4 ресурса), CLI, тесты.
