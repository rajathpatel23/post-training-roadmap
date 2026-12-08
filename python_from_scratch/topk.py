"""The k largest values, in one pass.

[3, 1, 5, 12, 2, 11] and k = 3 -> 12, 11, 5.
A min-heap of size k holds the winners. heap[0] is the smallest winner,
which is the first value a new number has to beat.
"""

import heapq


def topk(nums, k):
    if k <= 0:
        return []
    heap = []
    for n in nums:
        if len(heap) < k:
            heapq.heappush(heap, n)
        else:
            if n > heap[0]:
                heapq.heappop(heap)
                heapq.heappush(heap, n)
    return sorted(heap, reverse=True)


if __name__ == "__main__":
    print(topk([3, 1, 5, 12, 2, 11], 3))
    print(topk([3, 1, 5], 1))
    print(topk([10, 9, 8, 1], 3))
    print(topk([4, 4, 4], 2))
    print(topk([1], 3)) 
    print(topk([], 3))  
    print(topk([1, 2, 3, 4, 5], 0))
    print(topk([1, 2, 3, 4, 5], -1))
    print(topk([1, 2, 3, 4, 5], 10))
    print(topk([1, 2, 3, 4, 5], 100))
    print(topk([1, 2, 3, 4, 5], 1000))