"""Flatten INSERT/block transforms while retaining the original block name."""

from __future__ import annotations

from collections.abc import Iterator

from ezdxf.entities import DXFEntity, Insert


def flatten_insert_with_id(
    entity: Insert,
    *,
    counter: list[int] | None = None,
    depth: int = 0,
    max_depth: int = 8,
) -> Iterator[tuple[DXFEntity, str, str]]:
    if counter is None:
        counter = [0]
    block_name = str(entity.dxf.name)
    insert_id = f"{block_name}#{counter[0]}"
    counter[0] += 1
    if depth >= max_depth:
        return
    try:
        virtual = list(entity.virtual_entities())
    except Exception:
        return
    for child in virtual:
        if isinstance(child, Insert):
            yield from flatten_insert_with_id(
                child, counter=counter, depth=depth + 1, max_depth=max_depth
            )
        else:
            yield child, block_name, insert_id


def flatten_insert(entity: Insert, *, depth: int = 0, max_depth: int = 8) -> Iterator[tuple[DXFEntity, str]]:
    for child, block_name, _ in flatten_insert_with_id(entity, depth=depth, max_depth=max_depth):
        yield child, block_name
