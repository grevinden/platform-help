# html-parser

Вендорная копия бинаря `html-parser` из проекта
[bsl-analyzer](https://github.com/itrous/bsl-analyzer), коммит
`3c7a01db89482e226dfe63540c73026c2108ae1c`, лицензия MIT
(см. `LICENSE-MIT`). Назначение — извлечение корпуса справки
`platform_data.json` из архивов `shcntx_ru.hbk` / `shlang_ru.hbk`.

Изменения относительно исходного дерева:

* `Cargo.toml` отвязан от workspace: версии зависимостей заданы явно,
  добавлено поле `license = "MIT"`, зависимость `tracing` объявлена прямо;
* `Cargo.lock` зафиксирован для воспроизводимой сборки.

Код не менялся. Остальные крейты bsl-analyzer не копируются.
