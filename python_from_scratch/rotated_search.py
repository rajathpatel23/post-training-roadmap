"""Index of target in a rotated sorted array, or -1.

[4, 5, 6, 7, 0, 1, 2] was [0, 1, 2, 4, 5, 6, 7] rotated.
One side of mid is always sorted. Search that side only when
the target lies inside it.
"""




def find_pivot(nums):
    # 4, 5, 6, 7, 0, 1, 2
    left, right = 0, len(nums) - 1
    while left < right:
        mid = (left + right) // 2
        if nums[mid] > nums[right]:
            left = mid + 1
        else:
            right = mid
    return left

def binary_search(nums, target, left, right):
    while left <= right:
        mid = (left + right) // 2
        if nums[mid] == target:
            return mid
        elif nums[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
    return -1

def search_pivot(nums, target):
    if not nums:
        return -1
    pivot = find_pivot(nums)
    if pivot == 0 or target < nums[0]:
        return binary_search(nums, target, pivot, len(nums) - 1)
    return binary_search(nums, target, 0, pivot - 1)

if __name__ == "__main__":
    print(search_pivot([4, 5, 6, 7, 0, 1, 2], 0))
    print(search_pivot([4, 5, 6, 7, 0, 1, 2], 3))
    print(search_pivot([1], 1))
    print(search_pivot([1], 0))
    print(search_pivot([3, 1], 1))
    print(search_pivot([], 1))
