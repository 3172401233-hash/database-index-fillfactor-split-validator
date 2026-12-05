"""Pure B-tree routing and invariant helpers for simulated pages."""

from __future__ import annotations

from bisect import bisect_right
from typing import Dict, List, Optional, Sequence, Tuple

from .models import PageSpec, PageKind


class TreeError(ValueError):
    """Raised when a simulated tree cannot be traversed."""


def select_child_index(page: PageSpec, key: int) -> int:
    """Return the child index that should hold ``key``.

    Convention (see :class:`PageSpec`): ``children[i]`` covers the key range
    bounded by ``separators[i-1]`` (inclusive) and ``separators[i]``
    (exclusive).  ``bisect_right`` implements exactly that boundary rule.
    """
    if page.kind != PageKind.INTERNAL.value:
        raise TreeError("select_child_index requires an internal page: %s" % page.pid)
    if len(page.separators) + 1 != len(page.children):
        raise TreeError(
            "page %s has %d separators but %d children"
            % (page.pid, len(page.separators), len(page.children))
        )
    if page.separators != sorted(page.separators):
        raise TreeError("page %s separators are not sorted: %r" % (page.pid, page.separators))
    return bisect_right(page.separators, key)


def select_child(page: PageSpec, key: int) -> Optional[str]:
    index = select_child_index(page, key)
    if 0 <= index < len(page.children):
        return page.children[index]
    return None


def resolve_chain(
    pages: Dict[str, PageSpec],
    root_pid: str,
    key: int,
    max_depth: int = 128,
) -> Tuple[List[str], Optional[PageSpec], List[str]]:
    """Route ``key`` from ``root_pid``.

    Returns ``(chain, leaf_page, errors)`` where ``chain`` is root->...->leaf
    pid list.  Errors are human-readable strings; resolution never raises on
    a broken scenario (the validator turns them into findings).
    """
    chain: List[str] = []
    errors: List[str] = []
    current: Optional[str] = root_pid
    seen = set()
    while current is not None:
        if current in seen:
            errors.append("cycle detected at page %s" % current)
            break
        seen.add(current)
        page = pages.get(current)
        if page is None:
            errors.append("page %s referenced by chain is missing" % current)
            break
        chain.append(current)
        if len(chain) > max_depth:
            errors.append("chain exceeds max depth %d" % max_depth)
            break
        if page.kind == PageKind.LEAF.value:
            return chain, page, errors
        try:
            nxt = select_child(page, key)
        except TreeError as exc:
            errors.append(str(exc))
            break
        if nxt is None:
            errors.append("page %s has no child for key %d" % (page.pid, key))
            break
        current = nxt
    return chain, None, errors


def collect_leaf_keys(
    pages: Dict[str, PageSpec],
    root_pid: str,
    max_depth: int = 128,
) -> List[Tuple[str, int, str]]:
    """Return ``(leaf_pid, key, tid)`` for every leaf entry under root."""
    result: List[Tuple[str, int, str]] = []
    stack: List[str] = [root_pid]
    seen = set()
    depth = 0
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        page = pages.get(pid)
        if page is None:
            continue
        if page.kind == PageKind.LEAF.value:
            for entry in page.entries:
                result.append((page.pid, entry.key, entry.tid))
            continue
        depth += 1
        if depth > max_depth:
            raise TreeError("tree under %s exceeds max depth" % root_pid)
        for child in reversed(page.children):
            stack.append(child)
    return result


def tree_height(pages: Dict[str, PageSpec], root_pid: str) -> int:
    """Longest root->leaf chain length in pages (root counts as 1)."""
    memo: Dict[str, int] = {}

    def height(pid: str, visiting: Optional[set] = None) -> int:
        if pid in memo:
            return memo[pid]
        page = pages.get(pid)
        if page is None or page.kind == PageKind.LEAF.value:
            value = 1
        else:
            child_heights = [height(child) for child in page.children if child in pages]
            value = 1 + (max(child_heights) if child_heights else 0)
        memo[pid] = value
        return value

    return height(root_pid)


def find_roots(pages: Dict[str, PageSpec]) -> List[str]:
    """Pages with no parent pointer or whose parent is absent."""
    roots: List[str] = []
    for pid, page in pages.items():
        if page.parent is None or page.parent not in pages:
            roots.append(pid)
    return sorted(roots)


def subtree_pids(pages: Dict[str, PageSpec], root_pid: str) -> List[str]:
    """All page pids reachable from ``root_pid`` (DFS pre-order)."""
    result: List[str] = []
    stack = [root_pid]
    seen = set()
    while stack:
        pid = stack.pop()
        if pid in seen or pid not in pages:
            continue
        seen.add(pid)
        result.append(pid)
        page = pages[pid]
        if page.kind == PageKind.INTERNAL.value:
            for child in reversed(page.children):
                stack.append(child)
    return result


def expected_child_for_key(page: PageSpec, key: int) -> int:
    return select_child_index(page, key)


def key_in_child_range(
    pages: Dict[str, PageSpec],
    parent: PageSpec,
    child_index: int,
    key: int,
) -> bool:
    """Check whether ``key`` belongs to the range of ``parent.children[i]``."""
    seps = parent.separators
    if child_index > 0:
        if key < seps[child_index - 1]:
            return False
    if child_index < len(seps):
        if key >= seps[child_index]:
            return False
    return True


def format_chain(chain: Sequence[str]) -> str:
    return " -> ".join(chain)
