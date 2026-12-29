"""Regression tests for the R196 audit fix (R195/D1, fb-04c442b71d98)."""

from __future__ import annotations

from platform_help.search import Searcher


def test_ensure_weak_note_keeps_sentence_boundary_and_avoids_duplicate_advice():
    # 'message box': first sentence already advises object()/search().
    note1 = Searcher._ensure_weak_note({
        "weak": True,
        "hint": (
            "Совпадение найдено только как подстрока английского имени "
            "('messagebox' внутри english_name), точного имени в запросе нет; "
            "проверьте карточку через object() или search() с полным английским "
            "именем. Запрос 'message box' целиком совпадений не дал."
        ),
    })["weak_note"]
    assert "именем." in note1 and "именем Проверьте" not in note1
    assert note1.count("object()") == 1

    # 'ПолучитьИмяКомпьютера': advice appended as a separate sentence.
    note2 = Searcher._ensure_weak_note({
        "weak": True,
        "hint": (
            "Похожие по написанию имена справки — "
            "ПолучитьЗапретЗасыпанияКомпьютера. Точного совпадения нет."
        ),
    })["weak_note"]
    assert (
        note2 == "Похожие по написанию имена справки — "
        "ПолучитьЗапретЗасыпанияКомпьютера. "
        "Проверьте альтернативы через object()/search()."
    )
