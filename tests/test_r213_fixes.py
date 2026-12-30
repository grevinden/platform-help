"""Audit R213: wording-only clauses — pcn has no exact-name special case (it is
judged on the honest pre-1.0 score), suggested_query is limited to
non-shim-ifiable rejections, the semantic ceiling is 'at most 0.99', and the
picture-only name collision keeps its weak trio at full coverage. Also pins
the repaired R212 word glue.
"""

from __future__ import annotations

from platform_help.search import Searcher
from platform_help.server import create_server


def _schema() -> str:
    s = object.__new__(Searcher)
    s.versions = ["8.3.27.2490"]
    s.manifest = {}
    return str(
        create_server(s)._resource_manager._resources["help://schema"].fn()
    )


def test_pcn_no_exact_name_exception_clause():
    text = _schema()
    assert "Спец-случая для точного затребованного имени нет" in text
    assert "дд.мм.гггг формат" in text
    assert "ranking_unstable, а не исключение имени" in text


def test_suggested_query_shim_scope_clause():
    text = _schema()
    assert "count() без GROUP BY в этот перечень не входит" in text
    assert "suggested_query='SELECT * FROM card'" in text


def test_ceiling_is_at_most_099():
    text = _schema()
    assert "не превышает 0.99" in text
    assert "«максимум не больше 0.99», а не «всегда 0.99»" in text
    # the old 'always reaches 0.99' promise is gone from the clause
    assert "максимум становится 0.99" not in text


def test_picture_only_weak_collision_clause():
    text = _schema()
    assert "Исключение — затребованное имя, принадлежащее только картинке" in text
    assert "covered=['печать']" in text
    assert "сигнал коллизии имени, а не сомнение в покрытии" in text


def test_r212_glue_repaired():
    text = _schema()
    # the R212 clause lost its spaces at literal joins; now restored
    assert "правило двусторонне и детерминированно" in text
    assert "признавшаяся затребованным именем" in text
    assert "кап 0.99 сохраняется" in text
    for glued in ("двустороннеи", "затребованнымименем", "короткогоименного",
                  "значениезависело", "честноезначение", "кап0.99"):
        assert glued not in text