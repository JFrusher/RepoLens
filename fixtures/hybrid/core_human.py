def knn(points, q, k):
    # Partial selection sort: k is tiny, so this beats sorting everything.
    pts = list(points)
    for i in range(min(k, len(pts))):
        j = min(range(i, len(pts)), key=lambda m: (pts[m][0] - q[0]) ** 2 + (pts[m][1] - q[1]) ** 2)
        pts[i], pts[j] = pts[j], pts[i]
    return pts[:k]


def bbox(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def grid_index(points, cell):
    idx = {}
    for p in points:
        idx.setdefault((int(p[0] // cell), int(p[1] // cell)), []).append(p)
    return idx
