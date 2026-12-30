# Сборка и публикация

> **Осторожно:** `platform-help build` **удаляет** каталоги `--db` и
> `--sidecar` и собирает их заново. Для быстрой проверки используйте изолированные
> пути (`/tmp/...`), а не production `data/db`.

## Сборка базы из архивов

Вход — корневой каталог с подкаталогами версий:

```
/hbk/8.3.10.2772/shcntx_ru.hbk
/hbk/8.3.10.2772/shlang_ru.hbk
/hbk/8.3.18.1959/shcntx_ru.hbk
...
```

```sh
# локально
platform-help build --hbk-root /hbk --db data/db --sidecar data/sidecar

# или в контейнере
docker run --rm -v /hbk:/hbk -v "$PWD/data:/data" \
  ghcr.io/grevinden/platform-help:8.3.27.2490 build --hbk-root /hbk
```

Полная сборка трёх версий с нуля занимает около 80 минут и требует сервис
эмбеддингов (bge-m3 + bge-reranker-v2-m3, адрес `--embed-url`, по умолчанию
`http://192.168.1.99:60174`).

### Из готовых корпусов репозитория

Распарсенные корпуса всех трёх версий лежат в git:
`corpora/<версия>/platform_data.json.gz` + `manifest.json` (3,9 МБ). Архивы
`.hbk` не нужны: распаковка пропускается, sha256 каждого корпуса сверяется с
манифестом по распакованным данным.

```sh
platform-help build --reuse-corpora --corpus-root corpora \
  --db data/db --sidecar data/sidecar
```

### Из томов данных, без сервиса эмбеддингов

Готовые векторы живут в пер-версионных томах:

```
data/containers/<версия>/corpora/<версия>/platform_data.json.gz
data/containers/<версия>/corpora/<версия>/manifest.json
data/containers/<версия>/embeddings.db
data/containers/<версия>/manifest.json
```

`embeddings.db` — SQLite «ключ → вектор»: каждый вектор лежит под двумя
ключами — `canonical_id` + digest состояния и sha256 эмбеддившегося текста;
blob-ы дедуплицируются. Совпавший текст или неизменённое состояние переиспользуют
вектор, новыми считаются только появившиеся и изменённые фрагменты.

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

`--offline` превращает промах кэша в ошибку, `--cache FILE` подключает отдельный
файл кэша только для чтения, `--cache-out FILE` дописывает новые векторы.
Сборка из томов даёт побайтово те же ColBERT и sparse, те же плотные векторы и
те же результаты поиска, что и исходная база.

Сверка двух сборок — `scripts/compare-builds.py`: она сравнивает не байты
файлов, а состояние объектов (плотные векторы, заголовки, sparse-строки и
ColBERT-матрицы через `numpy.array_equal`), потому что порядок записей зависит
от порядка версий, а не от кэша.

Устройство сборки (двухключевой кэш, pack по страницам, `corpora/` в git) —
[`docs/PLAN.md` §7](PLAN.md).

## Публикация данных: `scripts/publish-data.sh`

Файлы публикуются отдельно от образов. Скрипт пакует `data/db`, `data/sidecar` и
каждый том из `data/containers` в `tar.zst`, режет их на части до 1,9 GiB (лимит
GitHub на ассет — 2 GiB), пишет `SHA256SUMS.txt` на части и на целый архив и
грузит всё в GitHub Release тегом `data-<новейшая версия>`; описание релиза —
`docs/install.md`, рядом грузится и `docs/changelog.md`.

```sh
TAG=data-8.3.27.2490 scripts/publish-data.sh
```

Переменные `DB`, `SIDECAR`, `CONTAINERS`, `STAGE`, `PART_SIZE`, `LEVEL`, `REPO`
переопределяют пути и нарезку. Нужен авторизованный `gh`.

## Образы

### Тома данных: `docker/Dockerfile.data`

По одному образу `FROM scratch` на версию — только `/data` с корпусом и
`embeddings.db`, без shell и Python:

```sh
docker build -f docker/Dockerfile.data \
  -t ghcr.io/grevinden/platform-help-data:8.3.10.2772 \
  data/containers/8.3.10.2772
docker push ghcr.io/grevinden/platform-help-data:8.3.10.2772
```

### Основной образ: корневой `Dockerfile`

Стадии: `extractor` (сборка `html-parser` из `vendor/html-parser`),
`python-deps` (пакет и зависимости), `base` — код без данных (её собирает CI:
`docker build --target base .`), `image` (по умолчанию) — копирует тома данных,
собирает из них `/data/db` + `/data/sidecar` с `--offline` и удаляет тома.
Сервис эмбеддингов при сборке не нужен.

```sh
docker build -t ghcr.io/grevinden/platform-help:8.3.27.2490 .
```

Версии томов задаются `--build-arg DATA_VERSION_1=…` (и `_2`, `_3`), реестр —
`DATA_IMAGE`. Слотов три; для большего числа версий добавьте `DATA_VERSION_4` и
соответствующие стадии.

## Схема деплоя (утверждена: A)

Утверждённая схема: **полный образ собирается локально мейнтейнером и пушится
в ghcr; прод тянет готовый образ**. Сборка на машине пользователя не
производится ни на одном шаге.

### Прод-развёртывание (пользователь: pull готового образа)

`compose.yaml` указывает `image: ghcr.io/grevinden/platform-help:latest` и не
содержит `build:`. Команда

```sh
docker compose up -d
```

только скачивает готовый образ (логин в ghcr со scope `read:packages`) и
поднимает контейнер (`43432 → 8000`). На момент фиксации `latest` указывает на
`8.3.27.2490-ux25` (digest `sha256:70bdab3c…`, см. раздел ux25 в
[changelog](changelog.md)); для фиксации версии — пиннинг-тег вместо `latest`.

### Релизный конвейер (мейнтейнер: локальная сборка + push)

1. клонировать репозиторий, внести изменения и закоммитить в `main` (или тег);
2. собрать и запушить data-образы (`docker/Dockerfile.data`, по тегу на
   версию);
3. **локально** собрать полный образ (`docker build -t
   ghcr.io/grevinden/platform-help:8.3.27.2490-uxNN .`) — стадия `image`
   офлайн-слияет data-образы, сервис эмбеддингов не нужен;
4. снять smoke-замеры собранного образа (`docker run` + проверка инструментов);
5. `docker push` тега `uxNN` и обновить `latest`.

### Почему CI не собирает полный образ

GitHub-hosted раннер имеет ~14 ГБ диска, полный образ ~68 ГБ — он физически не
помещается. Поэтому CI (`.github/workflows/ci.yml`) прогоняет только `ruff`,
`pytest` и сборку лёгкой code-only стадии `base` (docker/build-push-action,
`target: base`, без push); полный образ существует только в варианте локальной
сборки конвейера (схема A).

`.dockerignore` исключает из контекста сборки `data/`, `docs/`, `tests/`,
`corpora/` и локальные каталоги; образ не зависит от собранной локально базы —
тома берутся из data-образов на стадии `image`.

## Быстрые проверки после изменений

```sh
.venv/bin/ruff check src tests
.venv/bin/python -m pytest -q
```