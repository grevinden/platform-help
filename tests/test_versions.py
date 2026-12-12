"""Version history: one state per platform version, renames as aliases."""

from __future__ import annotations

from platform_help.cards import Graph, build_graph, merge_versions

V1, V2, V3 = "8.3.10.2772", "8.3.18.1959", "8.3.27.2490"


def type_article(name: str = "Тип", english: str = "Type") -> dict:
    return {"name": name, "english_name": english, "min_version": "8.0"}


def prop(
    name: str,
    english: str,
    *,
    description: str = "Описание.",
    min_version: str = "8.0",
) -> dict:
    return {
        "name": name,
        "english_name": english,
        "type_name": "Type",
        "min_version": min_version,
        "documentation": {"description": description},
    }


def ctor(variant: str, *, arity: int, description: str = "") -> dict:
    return {
        "type_name": "Type",
        "variant_name": variant,
        "min_version": "8.0",
        "parameters": [
            {"name": f"П{index}", "param_type": "Строка", "is_optional": False}
            for index in range(arity)
        ],
        "documentation": {
            "syntax": f"Новый Type({', '.join(f'<П{i}>' for i in range(arity))})",
            "description": description,
        },
    }


def graph(version: str, *, properties=(), constructors=()) -> Graph:
    corpus = {
        "types": [type_article()],
        "properties": list(properties),
        "constructors": list(constructors),
    }
    return build_graph(corpus, corpus_id=f"corpus-{version}", platform_version=version)


def by_name(graphs: list[Graph]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for graph in graphs:
        for card in graph.cards:
            in_version = card["version"]
            for _version in card.get("versions") or [in_version]:
                out.setdefault(card["name"], []).append(card)
    return out


def version_of_edges(graphs: list[Graph]) -> list[dict]:
    return [edge for graph in graphs for edge in graph.edges if edge["kind"] == "version_of"]


def test_identical_cards_are_stored_once() -> None:
    graphs = [graph(V1, properties=[prop("Свойство", "Property")]),
              graph(V2, properties=[prop("Свойство", "Property")])]
    result = merge_versions(graphs)

    cards = [card for g in graphs for card in g.cards if card["kind"] == "property"]
    assert result["merged_cards"] >= 1
    assert len(cards) == 1
    assert cards[0]["versions"] == [V1, V2]
    assert version_of_edges(graphs) == []


def test_changed_card_gets_history_edge() -> None:
    graphs = [graph(V1, properties=[prop("Свойство", "Property", description="Старое.")]),
              graph(V2, properties=[prop("Свойство", "Property", description="Новое.")])]
    merge_versions(graphs)

    cards = [card for g in graphs for card in g.cards if card["kind"] == "property"]
    assert len(cards) == 2
    assert {tuple(card["versions"]) for card in cards} == {(V1,), (V2,)}
    edges = version_of_edges(graphs)
    assert len(edges) == 1
    assert edges[0]["from_version"] == V1
    assert edges[0]["to_version"] == V2
    assert edges[0]["changed"] is True
    assert "description" in edges[0]["fields"]


def test_rename_is_one_object_with_an_alias() -> None:
    old = prop("ПрозрачныйФон", "Transparent", description="Фон.", min_version="8.2")
    new = prop("Прозрачный", "Transparent", description="Фон.", min_version="8.0")
    graphs = [
        graph(V1, properties=[old]),
        graph(V2, properties=[old]),
        graph(V3, properties=[old, new]),
    ]
    merge_versions(graphs)

    states = [card for g in graphs for card in g.cards if card["kind"] == "property"]
    assert len(states) == 2
    renamed = next(card for card in states if card["name"] == "Прозрачный")
    assert renamed["versions"] == [V3]
    assert renamed["aka"] == ["ПрозрачныйФон"]
    assert "прозрачныйфон" in renamed["keys"]
    assert "ПрозрачныйФон" in renamed["title_text"]
    older = next(card for card in states if card["name"] == "ПрозрачныйФон")
    assert older["versions"] == [V1, V2]

    # no version belongs to two states of one object
    canonical: dict[str, list[str]] = {}
    for card in states:
        canonical.setdefault(card["canonical_id"], []).extend(card["versions"])
    assert all(len(versions) == len(set(versions)) for versions in canonical.values())

    edges = version_of_edges(graphs)
    assert len(edges) == 1
    assert edges[0]["from_version"] == V2
    assert edges[0]["to_version"] == V3
    assert "name" in edges[0]["fields"]


def test_two_objects_sharing_a_wrong_english_name_stay_apart() -> None:
    graphs = [
        graph(V1, properties=[
            prop("Первый", "Same", description="Первый объект."),
            prop("Второй", "Same", description="Второй объект."),
        ]),
        graph(V2, properties=[
            prop("Первый", "Same", description="Первый объект."),
            prop("Второй", "Same", description="Второй объект."),
        ]),
    ]
    merge_versions(graphs)

    cards = [card for g in graphs for card in g.cards if card["kind"] == "property"]
    assert len(cards) == 2
    assert {card["canonical_id"] for card in cards} != {cards[0]["canonical_id"]}
    assert all(card["versions"] == [V1, V2] for card in cards)


def test_wrong_english_name_in_one_version_joins_the_fixed_identity() -> None:
    graphs = [
        graph(V1, properties=[
            prop("Первый", "Same", description="Первый объект."),
            prop("Второй", "Same", description="Второй объект."),
        ]),
        graph(V2, properties=[
            prop("Первый", "Same", description="Первый объект."),
            prop("Второй", "Second", description="Второй объект."),
        ]),
    ]
    merge_versions(graphs)

    cards = [card for g in graphs for card in g.cards if card["kind"] == "property"]
    assert len({card["canonical_id"] for card in cards}) == 2
    first = next(card for card in cards if card["name"] == "Первый")
    assert first["versions"] == [V1, V2]
    # The wrong English name is itself a change of state, not of identity.
    second = [card for card in cards if card["name"] == "Второй"]
    assert len(second) == 2
    assert sorted(tuple(card["versions"]) for card in second) == [(V1,), (V2,)]
    assert {edge["from_version"] for edge in version_of_edges(graphs)} == {V1}


def test_rename_pair_sharing_an_english_name_is_not_split() -> None:
    old = prop("Старое", "Same", description="Один объект.")
    new = prop("Новое", "Same", description="Один объект.")
    graphs = [
        graph(V1, properties=[old]),
        graph(V2, properties=[old]),
        graph(V3, properties=[old, new]),
    ]
    merge_versions(graphs)

    states = [card for g in graphs for card in g.cards if card["kind"] == "property"]
    assert len({card["canonical_id"] for card in states}) == 1
    renamed = next(card for card in states if card["name"] == "Новое")
    assert renamed["versions"] == [V3]
    assert renamed["aka"] == ["Старое"]


def test_two_attested_names_stay_two_identities() -> None:
    graphs = [
        graph(V1, properties=[
            prop("Первый", "Same", description="Первый объект."),
            prop("Второй", "Same", description="Второй объект."),
        ]),
        graph(V2, properties=[
            prop("Первый", "First", description="Первый объект."),
            prop("Второй", "Second", description="Второй объект."),
        ]),
    ]
    merge_versions(graphs)

    cards = [card for g in graphs for card in g.cards if card["kind"] == "property"]
    canonicals = {card["name"]: card["canonical_id"] for card in cards}
    assert len(set(canonicals.values())) == 2
    by_name: dict[str, set[str]] = {}
    for card in cards:
        by_name.setdefault(card["name"], set()).add(card["canonical_id"])
    assert all(len(seen) == 1 for seen in by_name.values())


def test_constructor_overloads_are_distinct_objects() -> None:
    graphs = [
        graph(V1, constructors=[ctor("По умолчанию", arity=1, description="С параметром."),
                                ctor("По умолчанию", arity=0)]),
        graph(V2, constructors=[ctor("По умолчанию", arity=1, description="С параметром."),
                                ctor("По умолчанию", arity=0)]),
    ]
    merge_versions(graphs)

    cards = [card for g in graphs for card in g.cards if card["kind"] == "constructor"]
    assert len(cards) == 2
    assert len({card["canonical_id"] for card in cards}) == 2
    assert all(card["versions"] == [V1, V2] for card in cards)


def test_empty_graphs_are_tolerated() -> None:
    assert merge_versions([])["states"] == 0
    one = graph(V1, properties=[prop("Свойство", "Property")])
    merge_versions([Graph(), one])
    names = [card["name"] for card in one.cards]
    assert {"Тип", "Свойство"} <= set(names)
