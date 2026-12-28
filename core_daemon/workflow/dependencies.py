"""Explicit prerequisites of independent workshop tasks. Only finished outputs count as ready inputs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection
from graphlib import CycleError, TopologicalSorter

from ..i18n import tr

Needs = dict[str, list[str]]


def validate(needs: Needs) -> None:
    """The caller has checked that the declarations have unique ids before indexing them."""
    for task, sources in needs.items():
        if not isinstance(task, str) or not task.strip():
            raise ValueError(tr("任务编号须为非空文字"))
        if not isinstance(sources, list):
            raise ValueError(tr("任务 {task} 的依赖须为任务编号列表", task=task))
        seen = set()
        for source in sources:
            if not isinstance(source, str) or source not in needs:
                raise ValueError(tr("任务 {task} 依赖的任务不存在：{source}", task=task, source=source))
            if source in seen:
                raise ValueError(tr("任务 {task} 重复依赖了 {source}", task=task, source=source))
            seen.add(source)
    try:
        TopologicalSorter(needs).prepare()
    except CycleError as exc:
        raise ValueError(tr("任务之间有循环依赖：{path}", path=" → ".join(exc.args[1]))) from exc


def _known(needs: Needs, tasks: Collection[str]) -> set[str]:
    selected = set(tasks)
    unknown = selected.difference(needs)
    if unknown:
        raise ValueError(tr("找不到这些任务：{tasks}", tasks=", ".join(sorted(unknown))))
    return selected


def ready(needs: Needs, done: Collection[str]) -> list[str]:
    """In declaration order, the next independent tasks of a validated plan."""
    finished = _known(needs, done)
    return [task for task, sources in needs.items() if task not in finished and finished.issuperset(sources)]


def releases(needs: Needs, done: Collection[str], active: Collection[str]) -> list[list[str]]:
    """Minimal subsets of active workers whose success alone makes another task runnable."""
    finished, waiting = _known(needs, done), _known(needs, active)
    groups = {frozenset(sources).difference(finished) for task, sources in needs.items()
              if task not in finished and task not in waiting}
    candidates = [group for group in groups if group and group < waiting]
    return sorted(sorted(group) for group in candidates if not any(other < group for other in candidates))


def affected(needs: Needs, changed: Collection[str]) -> set[str]:
    """All results invalidated by editing the named tasks of a validated plan, including those tasks."""
    lost = _known(needs, changed)
    consumers: dict[str, list[str]] = defaultdict(list)
    for task, sources in needs.items():
        for source in sources:
            consumers[source].append(task)
    queue = list(lost)
    for source in queue:
        for task in consumers[source]:
            if task not in lost:
                lost.add(task)
                queue.append(task)
    return lost
