"""Field paths that can be disclosed in a search response."""
from __future__ import annotations


def output_paths(index, selection=None, *, include_vectors=True):
    def leaves(field, path):
        if field.retrievable:
            if field.fields:
                for child in field.fields:
                    yield from leaves(child, f"{path}/{child.name}")
            else:
                yield path

    def resolve(path):
        fields = index.fields
        for name in path.split("/"):
            field = next((f for f in fields if f.name == name and f.retrievable), None)
            if field is None:
                raise ValueError(f"field is not retrievable: {path}")
            fields = field.fields or []
        return field

    if selection is None or selection == ["*"]:
        return [path for f in index.fields if include_vectors or not f.is_vector for path in leaves(f, f.name)]
    paths = []
    for path in selection:
        allowed = list(leaves(resolve(path), path))
        if not allowed:
            raise ValueError(f"field has no retrievable values: {path}")
        paths.extend(allowed)
    return list(dict.fromkeys(paths))


def retrievable_leaf(index, path):
    try:
        return output_paths(index, [path]) == [path]
    except ValueError:
        return False


def columns(paths):
    return list(dict.fromkeys(path.split("/")[0] for path in paths))


def project(doc, paths):
    tree = {}
    for path in paths:
        node = tree
        for name in path.split("/"):
            node = node.setdefault(name, {})

    def take(value, node):
        if not node or value is None:
            return value
        if isinstance(value, list):
            return [take(item, node) for item in value]
        if not isinstance(value, dict):
            return None
        return {name: take(value.get(name), child) for name, child in node.items()}

    return take(doc, tree) if tree else {}
