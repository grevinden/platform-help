# platform-help — справка платформы 1С как граф с гибридным поиском и MCP

Это поставка проекта `grevinden/platform-help`. Ниже — что это, зачем оно агенту,
как установить, как пользоваться и как добавлять новые версии платформы.

## 1. Зачем это нужно и чем решение лучше «просто текста справки»

`platform-help` превращает справку платформы 1С:Предприятие 8 в **граф объектов**
с гибридным поиском и MCP-сервером. В одной базе лежат сразу несколько версий
платформы (сейчас 8.3.10.2772, 8.3.18.1959, 8.3.27.2490); один вызов инструмента
возвращает всё окружение объекта и его историю.

Плюсы для агента и разработчика:

* **Один объект целиком, а не кусок страницы.** `object` отдаёт сигнатуру,
  параметры, типы, членов владельца, примеры, «см. также» и историю по версиям.
  Агенту не нужно собирать ответ из нескольких запросов.
* **Тексты статей внутри карточки.** Тип несёт описание, примечания, примеры и
  see_also из статьи справки; примеры — отдельные карточки. Поиск находит тип
  по смысловому описанию, а не только по имени.
* **Настоящая мультиверсионность.** Идентичная карточка хранится один раз и
  имеет `versions[]`. Разные состояния связаны рёбрами `version_of` с
  `from_version`, `to_version`, `changed`, `fields`, `similarity`. Переименование
  — алиас `aka` в одной личности, а не два разных объекта. Можно посмотреть,
  как метод изменился: например, `object("Прозрачный")` показывает
  `ПрозрачныйФон` в 8.3.10/8.3.18 и `Прозрачный` в 8.3.27.
* **Качество поиска проверено.** Golden-набор: MRR@10 0.8718, hit@1 0.8718.
  Слепой набор (17 вопросов 1С:Напарника, зафиксирован до прогона): при пуле
  реранка 200 — MRR@10 0.7917, hit@5 0.9412, hit@10 1.0. Пул 200 выбран
  по умолчанию; 400 не даёт прироста. Поиск состоит из 6 каналов: точное имя,
  FTS, плотные HNSW+DISKANN, sparse bge-m3, ColBERT MaxSim, реранк
  cross-encoder; слияние RRF + графовый буст.
* **Воспроизводимость без сервиса.** Готовые тома версий содержат все векторы;
  сборка из них (`--offline`) даёт те же cardinality и результаты. Проверено
  сравнением: 44 363 карточки, 219 553 текста sidecar, `RESULT: identical`.
* **Деградация без поломки.** Если сервис эмбеддингов недоступен, поиск
  продолжает работать на точном и полнотекстовых каналах.
* **Локально и без внешней БД.** SurrealDB embedded (`surrealkv://`), ColBERT
  FP16 и sparse CSR в бинарном sidecar; MCP на официальном SDK, streamable HTTP
  и stdio, без UI.

## 2. Что поставляется

1. **Код** в репозитории `grevinden/platform-help`, ветка `main`.
2. **Данные** в GitHub Release `data-8.3.27.2490`:
   * `platform-help-db.tar.zst` — SurrealDB: карточки, рёбра, плотные векторы;
   * `platform-help-sidecar.tar.zst` — ColBERT FP16 и разреженные векторы;
   * `platform-help-data-<версия>.tar.zst` — по одному тому на версию
     (корпус + `embeddings.db`);
   * `SHA256SUMS.txt` — контрольные суммы архивов и их частей.
3. **Docker-образы** в ghcr:
   * `ghcr.io/grevinden/platform-help:<версия>` — готовый MCP-сервер с базой;
   * `ghcr.io/grevinden/platform-help-data:<версия>` — том данных версии.

Файлы больше 1,9 GiB разрезаны на части `*.part-00`, `part-01`, … — GitHub
не принимает ассеты от 2 GiB. `SHA256SUMS.txt` покрывает и части, и собранный
архив.

## 3. Установка

### Вариант A. Готовый образ (самый быстрый)

Нужны Docker и авторизация в ghcr: пакеты требуют логина, анонимный pull
возвращает 401. Токен должен иметь scope `read:packages`:

```sh
echo "$GHCR_PAT" | docker login ghcr.io -u grevinden --password-stdin
```

```sh
docker pull ghcr.io/grevinden/platform-help:8.3.27.2490
docker run --rm -p 8000:8000 ghcr.io/grevinden/platform-help:8.3.27.2490
```

MCP доступен по `http://localhost:8000/mcp` (streamable HTTP). Для stdio:

```sh
docker run --rm -i ghcr.io/grevinden/platform-help:8.3.27.2490 stdio
```

Пример конфигурации клиента:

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

### Вариант B. Из исходников + готовые данные из релиза

```sh
git clone https://github.com/grevinden/platform-help.git
cd platform-help
python -m venv .venv
.venv/bin/pip install -e . --group dev
```

Скачайте из релиза `platform-help-db.tar.zst.part-*`,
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

Сервис эмбеддингов по умолчанию `http://192.168.1.99:60174`; адрес меняется
флагом `--embed-url` или переменной `PLATFORM_HELP_EMBED_URL`. Без него поиск
работает на лексических каналах.

### Вариант C. Сборка из готовых томов без сервиса эмбеддингов

Скачайте нужные `platform-help-data-<версия>.tar.zst.part-*`, соберите архивы,
проверьте суммы и распакуйте в `data/containers/<версия>`. Затем:

```sh
platform-help build --offline \
  --data data/containers/8.3.10.2772 \
  --data data/containers/8.3.18.1959 \
  --data data/containers/8.3.27.2490 \
  --db data/db --sidecar data/sidecar
```

Полная пересборка из `.hbk` с нуля — около 80 минут и требует сервиса
эмбеддингов; из томов — минуты и без сервиса.

## 4. Как пользоваться

MCP-инструменты:

| Инструмент | Что делает |
|---|---|
| `search(query, limit=8, version=None, kind=None)` | Гибридный поиск; ответ сгруппирован по объектам, у каждого `versions`, `states`, `changed`. |
| `object(name, version=None)` | Всё окружение объекта: сигнатура, параметры, типы, члены, примеры, связи, история. Имя можно `РегистрНакопления.Остатки`. |
| `graph(mode, …)` | `neighbors` — соседи, `similar` — семантически близкие, `path` — путь, `edges` — поиск по тексту связей. |
| `sql(query)` | Read-only SurrealQL к `card`, `manifest`, `synonym`, `relation_meta` и таблицам связей. |

Ресурсы: `help://stats`, `help://versions`, `help://schema`, `help://relations`.

Пример: «какие методы возвращают таблицу значений» — `graph(mode="edges",
query="возвращает таблицу значений")`: ответом будут сами рёбра с типом
результата, а не только карточки.

Фильтр `version` необязателен: без него поиск идёт по всем версиям, а
`object` берёт состояние из новейшей. Пул реранка по умолчанию 200,
переопределяется `--rerank-pool` у `serve` и `eval`.

Проверка качества:

```sh
platform-help eval --db data/db --sidecar data/sidecar --limit 10
platform-help eval --db data/db --sidecar data/sidecar \
  --golden src/platform_help/blind.json
```

## 5. Как добавлять новую версию платформы

1. Подготовьте вход: `<root>/<версия>/shcntx_ru.hbk` и
   `<root>/<версия>/shlang_ru.hbk`. Можно использовать готовые корпуса
   `corpora/<версия>/platform_data.json.gz` — тогда `.hbk` не нужны.
2. Пересоберите базу со всеми версиями (новая версия добавляется к старым, а не
   вместо них):

   ```sh
   platform-help build --hbk-root /hbk \
     --db data/db --sidecar data/sidecar \
     --cache-out data/cache.db
   # или из готовых корпусов:
   platform-help build --reuse-corpora --corpus-root corpora \
     --db data/db --sidecar data/sidecar
   ```

   Идентичные карточки попадут в `versions[]` существующих состояний;
   изменённые состояния получат новые `version_of`-рёбра с полями
   `from_version`, `to_version`, `changed`, `fields`, `similarity`.
3. Нарежьте тома и проверьте, что сборка из них совпадает с эталоном:

   ```sh
   platform-help pack --db data/db --sidecar data/sidecar \
     --corpora corpora --out data/containers
   scripts/compare-builds.py --a <эталон>/db --b data/db \
     --a-sidecar <эталон>/sidecar --b-sidecar data/sidecar
   ```
4. Прогоните `eval` на golden и blind наборах, зафиксируйте метрики.
5. Опубликуйте данные: `TAG=data-<новейшая версия> scripts/publish-data.sh`.
   Скрипт сам нарежет архивы, посчитает `SHA256SUMS.txt` и загрузит ассеты
   в GitHub Release.
6. Соберите и опубликуйте образы. Для `docker push` нужен токен со scope
   `write:packages` (токена `gh auth token` с `repo`/`workflow` недостаточно):

   ```sh
   printf '%s' "$GHCR_PAT" | docker login ghcr.io -u grevinden --password-stdin
   docker build -f Dockerfile.data \
     -t ghcr.io/grevinden/platform-help-data:<версия> data/containers/<версия>
   docker push ghcr.io/grevinden/platform-help-data:<версия>
   docker build \
     --build-arg DATA_VERSION_1=<старая> \
     --build-arg DATA_VERSION_2=<старая> \
     --build-arg DATA_VERSION_3=<новая> \
     -t ghcr.io/grevinden/platform-help:<новейшая> .
   docker push ghcr.io/grevinden/platform-help:<новейшая>
   ```

   Для трёх и более версий добавьте `DATA_VERSION_4` и соответствующие
   стадии/копирование в `Dockerfile` — пока в нём три слота.

## 6. Устройство и лицензии

* Граф: типы, методы, свойства, конструкторы, глобальные функции, примеры;
  10 видов рёбер, у каждого текст, направление, вес и провенанс.
* Хранилище: SurrealDB embedded; ColBERT FP16 и sparse CSR — в sidecar.
* Лицензии: код MIT (`LICENSE`), `vendor/html-parser` MIT; тексты справки
  принадлежат ООО «1С-Софт» (`NOTICE`). Проект не связан с 1С и не одобрен ею.

## MCP UX contract (ux8, 8.3.27.2490-ux8)

* `sql` теперь всегда возвращает один JSON-объект `{ok,rows,count,truncated,...}`;
  ошибки read-only guard — `{ok:false,is_error:true,error,hint}` с русскими текстами.
* `search` имеет детерминированный порядок при равных score и поля `owner`/`type_name`.
* `graph(edges)` нормализует score к 0..1 и дедуплицирует state-дубли canonical-рёбер.
* Programmatic aliases/hygiene: `КолонкиТаблицыЗначений` → `КоллекцияКолонокТаблицыЗначений`;
  мусорные `<...>`/`;`-карточки не попадают в top-results и подсказки.
* Все контракты `search/object/graph/sql` сохранены; ответы дополнены без удаления инструментов.

### ux9

* Улучшено ранжирование `graph(edges)` для русских словоформ и составного имени `ТаблицаЗначений`.
* `object` честно обрабатывает короткие аббревиатуры вместо выдуманных алиасов.
* `sql` добавляет `error_ru` при синтаксической ошибке с кириллицей в запросе.

## MCP structured output (ux10, 8.3.27.2490-ux10)

* `search`, `object`, `graph` и `sql` объявляют `outputSchema` и возвращают `structuredContent`.
* `sql` дублирует один и тот же JSON-объект в text content и structuredContent; при ошибке guard/выполнения
  выставляется MCP-level `isError=true` (помимо `"ok":false,"is_error":true` в payload).
* Пустой результат остаётся успешным: `rows=[]`, `count=0`, `isError=false`.
## ux11 (8.3.27.2490-ux11): устранение регрессий поиска после ux10

Найдено внешним аудитом ux10 (оценка 6/10): жёсткий `known_lex`-гейт
отсекал ~50% валидных состояний (`ИнтернетПрокси`, `ФайловыйПоток`,
`МенеджерЗаписи`), а clamp score вместе с приоритетом `kind` инвертировал
реранк (релевантный метод `НайтиСтроки` оказывался на 6-м месте).

* Удалён фиксированный список «известных слов». Deferred-miss теперь
  data-driven: exact/FTS/триграммы проверяются по самой базе (`_lexical_probe`),
  языковая проверка применяется только к английской прозе, а валидные
  длинные идентификаторы больше не попадают в пустой miss.
* Ранживание прозы опирается на `sources.rerank`; убран clamp,
  создававший плато score и поднимавший менее релевантные карточки.
* `search.limit` ограничен 50 с `truncated:true` при запросе больше капа.
* `object`: неоднозначные имена (`Колонки`) помечаются `ambiguous` с
  альтернативами; при найденном владельце не-типа больше не выдаются
  ложные `member_suggestions` (`РегистрСведений.Записать`).
* `graph`/`object`: validation-ошибки на русском и с MCP-level `isError=true`;
  все четыре инструмента объявляют значимые `outputSchema` и
  `annotations.readOnlyHint=true`.
* `sql`: исправлена опечатка в подсказке `SELEKT` → `SELECT`, `error_ru`
  выдаётся только при кириллическом `AS`, при усечении результата
  добавляется `note` про кап в 200 строк.

Контракт инструментов `search/object/graph/sql` сохранён: удалений и
переименований нет, добавлены только поля и уточнённые формы ошибок.

## ux12 (8.3.27.2490-ux12): исправление outputSchema инструмента `object`

`ObjectPayload` объявлял `members` и `types` как списки, хотя `Searcher.object()`
возвращает для них группы (`methods`/`properties`/`constructors` и
`returns`/`params`/`property`/`element`). Валидация `structuredContent` в MCP SDK
отвергала ответ, и `object()` падал с `Error executing tool object` для любого
найденного объекта, включая алиасы и неоднозначные имена.

* Типы полей в `ObjectPayload` приведены к фактическим:
  `members: dict`, `types: dict`; остальные поля контракта не изменились.
* Добавлен тест `test_object_payload_accepts_grouped_members_and_types`,
  прогоняющий realistic payload через `tool.run(..., convert_result=True)`.
* Проверено живым JSON-RPC против образа ux12: `object` по алиасу
  `КолонкиТаблицыЗначений`, неоднозначному `Колонки`, `ТаблицаЗначений.Колонки`
  и `ТаблицаЗначений.НайтиСтроки` возвращает `isError=false`, а поля
  `alias_used`/`alias_of`/`ambiguous` на месте.

## ux13 (8.3.27.2490-ux13): устранение validation-noise и кэш положительных поисков

Аудит ux11 (вердикт 4/10) после исправления P0-краша `object` отметил trifle-дефекты,
устранённые в ux13:

* Аргументы инструментов переведены на проверку внутри вызова: пустые `query`/`name`,
  неизвестный `kind`, `mode` и `direction` теперь дают русскую ошибку,
  `isError=true` и валидный `structuredContent`, а не английский текст pydantic
  с `structuredContent=null`. InputSchema стал мягче (enum → str), но инструменты
  `search/object/graph/sql` и их поля сохранены.
* `_suggest()` фильтрует кандидатов по сходству с запросом: шумные trigram-
  подсказки (`ЧеловекКоторогоНет` → `ПочтовоеСообщение`, `*Объект`) больше не выдаются.
* Добавлен ограниченный кэш положительных результатов `search` (256 записей,
  ключ включает запрос/limit/version/kind). Повторidentical-запроса отвечает ~0 с
  вместо 3–12 с на внешний embedding/rerank.

## ux14 (8.3.27.2490-ux14): семантика промахов и прозрачная резолюция

Независимый аудит ux12 (7/10, блокеров нет) указал на три оставшихся UX-нюанса:

* `object`: промах (`found:false`) — легитимный результат, а не ошибка,
  поэтому поле `resolved:false`/`resolved:true` явно отделяет «объект не найден»
  от «вызов упал». `ok` остаётся `true`, `isError` — `false`.
* `search`: для прозовых запросов с несколькими карточками методов с одним
  именем, но разными владельцами, ответ добавляет `overloaded` и русский `hint`
  с просьбой уточнить владельца (`Тип.Метод`); это снимает шум вида
  «как записать документ» → `ДокументPDF.Записать`, `ТекстовыйДокумент.Записать`.

## ux15 (8.3.27.2490-ux15): защита от мусорных запросов и тяжёлого SQL

Финальный аудит ux14 (7.5/10) подтвердил: `overloaded`/кап `search` на месте,
но остались два реальных риска:

* Бескириллические запросы без лексической опоры (`asdkjhasdkjh 12345 !!!!!`)
  проходили только по dense-каналу и выдавали уверенный мусор. Теперь для любого
  запроса без кириллицы требуется exact/FTS/триграммный кандидат или известный
  EN→RU мост; иначе — быстрый miss с русским `hint`.
* `sql` с большим `LIMIT` выполнял полный scan (замер аудита: ~48 с на
  `SELECT * FROM card LIMIT 100000`) и молча отдавал огромный ответ. Теперь
  одиночный верхнеуровневый `LIMIT > 200` до выполнения переписывается в `LIMIT 200`,
  ответ содержит `truncated:true` и русское пояснение; дополнительно капируется
  число верхнеуровневых строк (как и вложенных коллекций).

Ожидания по задержкам (при разделяемом embedding-хосте): первый уникальный
`search` ~3 с (выбросы до 20 с на прогреве); повтор идентичного запроса ~0.002 s
за счёт кэша положительных результатов на 256 записей; `object`/`graph` ~0.8 с; `sql`-guard ~0.002 с.

Добавлены тесты `test_nonnumeric_latin_junk_is_rejected_before_dense` и
`test_sql_large_limit_is_capped_before_execution`; `ruff` и `pytest` зелёные.

## ux16 (8.3.27.2490-ux16): явный кап search и намерение «методы»

Повторный аудит ux15 (8.5/10, блокеров нет) оставил три замечания:

* `search(query, limit=100000)` возвращал `truncated:true` при 50 результатах,
  но без пояснения, откуда взялось 50. Теперь все ответы с усечением
  (включая быстрые miss-пути) несут русский `note` с запрошенным limit и капом 50.
* Запросы с явным намерением «методы …» / «methods …» ранжируют карточки
  методов выше свойств, даже если cross-encoder сильнее оценял описание свойства;
  для остальных прозовых запросов порядок намеренно не меняется.
  Если в топе всё же нет методов, добавляется `hint` про `object('Тип') → members.methods`.
* В README задокументированы `graph.edges.score` (0..1), `score_raw` и ключ дедупа
  по каноническим конечным точкам рёбер.

Добавлены тесты `test_search_limit_cap_has_explicit_note`,
`test_method_intent_ranks_methods_above_properties` и
`test_method_intent_loads_low_ranked_methods`; `ruff` и `pytest` зелёные.

## ux17 (8.3.27.2490-ux17): честные мета-поля кэша и чистые подсказки

Финальный аудит ux16 (9/10, блокеров нет) нашёл два реальных дефекта и
ряд мелких шероховатостей. Исправлено:

* Мета-поля `truncated`/`note` больше не «протухают» в кэше. Оба кэша
  (`positive` и `miss`) хранят копию ответа, а публичный `search()`
  перезаписывает эти поля на основе **текущего** `limit`: после
  `limit=80000` повтор с `limit=50` даёт `truncated:false` без `note`,
  а `limit=61` — `note` ровно с `limit=61`.
* Восстановлена секция ux16 выше: убраны случайно склеенные остатки ux13
  («порт 8026») и перечислены все три добавленных теста.
* `version_note.note` переведён на русский; `limit<0` в `hint` показывает
  запрошенное значение, а не всегда 0.
* `suggestions` больше не возвращают точное совпадение с запросом (например,
  `['ТаблицаЗначений']` при неверной версии). Для одиночных опечаток добавлен
  ограниченный поиск по внутренним триграммам с ранжированием через
  `difflib`: `НаитиСтроки` теперь подсказывает `НайтиСтроки`, а не
  алфавитные «Наименования»; при промахе только по `version` (имя найдено)
  подсказки по написанию больше не выдаются.
* `sql`: `error_ru` при кириллическом псевдониме после `AS` распознаёт и
  кавычки (`AS "имя"`, `AS 'имя'`): SurrealQL требует backticks.

Проверено: `ruff` и `pytest` зелёные; живой JSON-RPC smoke на новой версии;
образ опубликован с подтверждённым digest.


## ux18 (8.3.27.2490-ux18): члены параметризованных типов и устойчивый контракт

Аудит ux17 (9/10, блокеров и регрессий нет) нашёл четыре новых пункта. Все
исправления программные: корпус и production-база не пересобирались.

* **Члены параметризованных типов.** В справке 1С методы типов вида
  `СправочникМенеджер.<Имя справочника>` хранятся как карточки с именем
  `<Имя>; настоящее имя метода лежит в начале `syntax` (`НайтиПоКоду(<Код>)`).
  Теперь `object()` показывает такое имя с полями `parameterized:true` и
  `name_template`, путь `Тип.Метод` резолвится по сигнатуре, а при пустом
  списке членов базового типа выдаётся `hint` про параметризованную форму.
* **Подсказки в `search()`.** Ранний miss-путь для одиночного идентификатора
  теперь всегда вызывает `_suggest()`, поэтому `НаитиСтроки` подсказывает
  верное имя так же, как `object()`. Повторные мусорные запросы попадают в
  miss-кэш и не платят за вложения повторно.
* **`outputSchema` дополнен** реально возвращаемыми ключами: `changed`,
  `version_note`, `parent_found`, `member_suggestions` (object) и
  `found`, `object`, `similar`, `path`, `length`, `total_edges`,
  `truncated`, `relations_scanned` (graph).
* **Аргументы не того типа** (включая `null` для `limit` и числа вместо имени)
  нормализуются до валидации: ответ остаётся русским и содержит
  `structuredContent`, а не английский текст pydantic.
* Мелкое: `query` эхом возвращается в ошибке `kind=bogus`; формулировки
  `error_ru` унифицированы; `edges` с запросом про параметры получает hint
  про `relation='param_type'`.

Добавлены тесты `test_parameterized_members_get_real_name_from_syntax`,
`test_search_bare_identifier_typo_has_suggestion`,
`test_wrong_type_arguments_stay_in_russian_contract` и
`test_output_schemas_cover_real_payload_keys`; `ruff` и `pytest` зелёные
(131 test).

## ux19 (8.3.27.2490-ux19): стоимость рёбер и честные детали контракта

Аудит ux18 (9/10, блокеров и регрессий нет) показал остатки, которые мешают
агенту на слепых сценариях. Исправлено программно, без пересборки данных:

* **`graph mode=edges` стал быстрым.** Причина 48–63 с: в SurrealDB FULLTEXT-индекс
  не используется, когда `LIMIT` передан параметром (`LIMIT $k`) — движок сканировал
  всю таблицу связей за 13–24 с на пробу. Теперь предел подставляется целым
  литералом (`LIMIT 20`): первый запрос ~0.3 с вместо ~56 с. Добавлен кэш ответов
  `edges` (128 записей, копии), повтор не обращается к БД.
* **`object()` кэшируется** (256 записей по имени и версии, глубокие копии):
  повтор того же объекта не стоит 0.9–3.7 с.
* **`_display_member()` применён в `graph`** (`neighbors`, `path`, `edges`):
  `<Имя` больше не протекает в концы рёбер. Для этого проекции `neighbors`
  и `edges` дополнительно читают `syntax`, который и содержит настоящее имя;
  после восстановления поле `syntax` из ответа удаляется. Соседи дедуплируются
  по `canonical_id`, а не по record ID версии.
* **`outputSchema` graph** дополнен семью реально возвращаемыми ключами:
  `source`, `target`, `name`, `suggestions`, `parent_found`,
  `member_suggestions`, `member_suggestions_names`.
* **Подсказки по членам** больше не смешивают типы с методами: кандидаты
  фильтруются по `kind` (`method`/`property`/`constructor`), шаблонные имена
  восстанавливаются, хинт говорит «связанные члены», а не «это члены этого типа».
* **Списки/объекты вместо скаляров** теперь дают русскую ошибку с
  `structuredContent` и `isError=true`, а не молча сбрасывают фильтр.
* Тест N4 для `sql` приведён к живому поведению (`42` — не SQL: guard error с
  `rows:[]`/`count:0`).

Новые тесты: `test_edges_uses_literal_limit_and_is_cached`,
`test_object_result_is_cached`, `test_collection_arguments_are_russian_structured_errors`;
`ruff` и `pytest` зелёные (136 test).

## ux20 (8.3.27.2490-ux20): честный path-miss

Независимый аудит ux19 нашёл регрессию: `graph(mode="path")` с неразрешимым
`source` или `target` падал с `isError=true` и английским текстом без
`structuredContent`. Исправлено без пересборки данных:

* если одна из точек не разрешена, поле `source`/`target` больше не
  подставляется со значением `null`; объект добавляется в ответ только если
  найден;
* `GraphPayload.source/target` расширены до `Any` (`NotRequired`), чтобы
  схема отражала реальные miss-ответы;
* добавлен тест `test_path_miss_returns_structured_russian_result`.

Живой аудит ux20: 9/10, блокеров и регрессий нет; 6/6 path-miss кейсов дают
`isError=false`, структурированный русский ответ и `found=false`. Образ:
`ghcr.io/grevinden/platform-help:8.3.27.2490-ux20`, digest
`sha256:dba32c9fc2e7a99fe47aeb698c972654b1ff018258e2e14bd60e396eb9e96c6e`.

## ux21 (8.3.27.2490-ux21): последние замечания аудита ux20

Аудит ux20 (9/10) оставил четыре немешающих, но проверяемых дефекта. Все
исправлены программно, без разрушительного `build`:

* **Полный шаблон параметризованного члена.** `name_template` больше не равно
  обрезанному `<Имя`; он восстанавливается из суффикса `type_name`
  (например `<Имя справочника>`). Если восстановить нельзя — поле не
  включается в ответ, а не несёт ложное значение. Проекции `neighbors` и `members` читают `type_name`
  и удаляют его из ответа, чтобы формат остался прежним.
* **Версия вне списка.** `search` отвергает неизвестную версию до векторного
  поиска и возвращает `available_versions` и перечень в русском `hint`.
* **`SELECT DISTINCT version FROM manifest`** теперь обрабатывается программно
  по `manifest.versions[].version`: `ok=true`, строки `{version}` и корректный
  `truncated` для `LIMIT`. Документация обновлена.
* **`sql` parse-hint** явно рекомендует backticks или ASCII-псевдоним для
  кириллических имён/псевдонимов.

Новые/обновлённые тесты: `test_display_member_omits_template_when_it_cannot_be_restored`,
`test_sql_distinct_version_from_manifest_is_supported`,
`test_search_unknown_version_lists_available_versions_without_embedding`,
проверки полного шаблона в `test_graph_neighbors_restores_parameterized_member_names`
и `test_edges_loads_syntax_to_restore_endpoint_names`, обновлённая проверка
схемы `search`. `ruff` и `pytest` зелёные (140 test).

Образ: `ghcr.io/grevinden/platform-help:8.3.27.2490-ux21`, digest
`sha256:a7cd87bbb12ef010ffb8971e0c458f9bb45494b8b80a09c5ce5fc8cbf82a8862`.

## ux22 (8.3.27.2490-ux22): параллелизм и типизированные схемы инструментов

Два изменения, сильнее всего влияющие на удобство агенту:

* **Убрано ожидание головы очереди (HOL).** Раньше весь `Searcher`
  сериализовался одним замком: sql/object ждали завершения идущего поиска
  секундами (замер на ux21: первый sql — 16 647 мс). Теперь две раздельные
  области блокировки: `_cache_lock` только для bounded-кэшей и `_db_lock`
  строго на раунд-трип единственного соединения SurrealKV (все запросы идут
  через `Searcher._execute`); сеть embedding/rerank и тяжёлые вычисления —
  вне замков, `neighbors` мемоизирован (том неизменяем, запись не устаревает).
  Замеры: wall двух свежих search параллельно относится к одиночному как 1,06
  (было 1,69), первый sql во время поиска — 3 мс, стресс 8 потоков × 25
  смешанных вызовов — 200/200 без ошибок (включая `path` и `similar`);
  дешёвые операции «во время поиска» не медленнее solo (дельта ≤ 10 мс).
  Методика и числа: `docs/PLAN.md` §22.
* **Типизированные входные схемы.** Все параметры `search`/`object`/`graph`/
  `sql` объявлены в `tools/list` с `type`, русскими `description`, `enum`
  (`mode`, `direction`, `kind`, `relation`, `version` — версии этого сервера)
  и `required` (`search.query`, `object.name`, `sql.query`); границы `limit`
  соответствуют реальному срезу. Рантайм-валидация осталась внутри
  инструментов: на любой некорректный ввод агент по-прежнему получает
  русские `hint`/`error_ru` и `structuredContent`, enum консультативен.
  Подробности: `docs/PLAN.md` §23.

Новые тесты: `tests/test_parallelism.py` (перекрытие двух search, sql без
ожидания сети, сериализация раунд-трипов, мемоизация `neighbors`, стресс
8×25), проверки входных схем и «консультативного» enum в
`tests/test_server_contract.py`. `ruff` и `pytest` зелёные (147 тестов).

Образ: `ghcr.io/grevinden/platform-help:8.3.27.2490-ux22`, digest
`sha256:08a1d6eb07f3b3b607c61215fc61c75d564a79ab7ae754d2f737fe2f96d7784d`.