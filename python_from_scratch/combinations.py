"""Unique combinations that sum to target. Each element is used once.

[1, 2, 2, 3] and target 4 -> [1, 3] and [2, 2].
The two 2s are different elements, so [2, 2] is legal.
[1, 2] built from the first 2 and [1, 2] built from the second 2 are the same
combination, so the search keeps only one of them.
"""

def combinations(nums, target):
    nums = sorted(nums)
    found = []
    path = []

    def search(start, remaining):
        if remaining == 0:
            found.append(path[:])
            return
        for i in range(start, len(nums)):
            if nums[i] > remaining:
                break
            if i > start and nums[i] == nums[i - 1]:
                continue
            path.append(nums[i])
            search(i + 1, remaining - nums[i])
            path.pop()
    search(0, target)
    return found





# def combinations(nums, target):
#     nums.sort()
#     output = []
#     def dfs(start, end, res):
#         if end == 0:
#             output.append(res[:])
#             return
#         for i in range(start, len(nums)):
#             if i > start and nums[i] == nums[i - 1]:
#                 continue
#             res.append(nums[i])
#             dfs(i + 1, end - 1, res)
#             res.pop()
#     dfs(0, target, [])
#     return output


if __name__ == "__main__":
    for combo in combinations([1, 2, 2, 3], 4):
        print(combo)
