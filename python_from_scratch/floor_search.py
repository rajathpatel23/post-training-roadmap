"""Floor search, from an empty function.

floor(nums, target) returns the greatest value in nums that is still <= target.
nums is sorted ascending. No such value means None.

[1, 3, 4, 7, 9] and target 5 -> 4
"""


def floor(nums, target):
    lo, hi = 0, len(nums) - 1
    found = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if nums[mid] <= target:
            found = nums[mid]
            lo = mid + 1
        else:
            hi = mid - 1
    return found


if __name__ == "__main__":
    nums = [1, 3, 4, 7, 9]
    print(floor(nums, 5))
    print(floor(nums, 1))
    print(floor(nums, 0))
    print(floor(nums, 9))
    print(floor(nums, 100))
    print(floor([], 5))
