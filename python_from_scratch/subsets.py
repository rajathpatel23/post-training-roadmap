"""Every subset of distinct numbers. Order does not matter.

[1, 2, 3] -> eight subsets, including [] and [1, 2, 3].
At each index, take the number or skip it.
"""


def subsets(nums):
    output = []
    def dfs(start, path):
        output.append(path[:])
        for i in range(start, len(nums)):
            path.append(nums[i])
            dfs(i + 1, path)
            path.pop()
    dfs(0, [])
    return output

if __name__ == "__main__":
    print(subsets([1, 2, 3]))
    print(subsets([0]))
    print(subsets([]))
