"""Can you finish every course? prerequisites[i] = [course, must_come_first].

2 courses, [[1, 0]] -> True. Take 0, then 1.
2 courses, [[1, 0], [0, 1]] -> False. Each requires the other.
"""
import collections
def can_finish(num_courses, prerequisites):
    graph = collections.defaultdict(list)
    for course, prerequisite in prerequisites:
        graph[course].append(prerequisite)
    visited = set()
    def dfs(course):
        if course in visited:
            return False
        visited.add(course)
        for prerequisite in graph[course]:
            if not dfs(prerequisite):
                return False
        visited.remove(course)
        return True
    for course in range(num_courses):
        if not dfs(course):
            return False
    return True
    ...


if __name__ == "__main__":
    print(can_finish(2, [[1, 0]]))
    print(can_finish(2, [[1, 0], [0, 1]]))
    print(can_finish(1, []))
