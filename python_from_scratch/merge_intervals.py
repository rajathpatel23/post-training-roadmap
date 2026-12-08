"""Merge overlapping intervals.

[[1, 3], [2, 6], [8, 10], [15, 18]] -> [[1, 6], [8, 10], [15, 18]]
[[1, 4], [4, 5]] -> [[1, 5]]
Touching at an endpoint counts as an overlap.
"""


def merge(intervals):
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = []
    prev_start, prev_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= prev_end:
            prev_end = max(prev_end, end)
        else:
            merged.append([prev_start, prev_end])
            prev_start, prev_end = start, end
    merged.append([prev_start, prev_end])
    return merged   



if __name__ == "__main__":
    print(merge([[1, 3], [2, 6], [8, 10], [15, 18]]))
    print(merge([[1, 4], [4, 5]]))
    print(merge([[1, 4], [0, 4]]))
    print(merge([]))
