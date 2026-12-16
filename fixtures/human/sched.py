import heapq
import time


def due(tasks, now):
    heap = [(t["at"], i, t) for i, t in enumerate(tasks)]
    heapq.heapify(heap)
    ready = []
    while heap and heap[0][0] <= now:
        ready.append(heapq.heappop(heap)[2])
    return ready


def backoff(attempt, base=0.5, cap=30.0):
    return min(cap, base * 2**attempt)


def run(task, retries=3):
    for attempt in range(retries):
        try:
            return task["fn"]()
        except OSError:
            time.sleep(backoff(attempt))
    raise RuntimeError("gave up")
