"""Schedule released work at a bounded startup cost."""

from functools import cache


def choose_visible(jobs, *, clock, resident, startup):
    """Return the first job of a maximum-throughput plan over visible jobs.

    A switch consumes the configured startup quanta. Ties minimize worker
    switches before using the ordinary deadline and affinity ordering.
    """
    if type(startup) is not int or startup < 1:
        raise ValueError("startup must take a positive number of quanta")
    candidates = tuple(sorted(jobs, key=lambda j: (j["due"], j["actor"] != resident, j["id"])))
    if any(job["ready"] > clock for job in candidates):
        raise ValueError("only released tasks are visible to the planner")

    def actions(now, active, remaining):
        loading = set()
        for index, job in enumerate(candidates):
            if not remaining & (1 << index) or job["due"] < now:
                continue
            actor = job["actor"]
            if active == actor:
                yield index, now + 1, actor, remaining ^ (1 << index), 1, 0
            elif actor not in loading and now + startup <= job["due"]:
                loading.add(actor)
                yield index, now + startup, actor, remaining, 0, -1

    @cache
    def value(now, active, remaining):
        best = (0, 0)
        for _, later, actor, backlog, served, switch in actions(now, active, remaining):
            n, score = value(later, actor, backlog)
            best = max(best, (served + n, switch + score))
        return best

    pending = (1 << len(candidates)) - 1
    selected = None
    score = (0, 0)
    for index, later, actor, backlog, served, switch in actions(clock, resident, pending):
        n, switches = value(later, actor, backlog)
        candidate = (served + n, switch + switches)
        if candidate > score:
            score = candidate
            selected = candidates[index]
    return selected
