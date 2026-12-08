"""Minutes until every fresh orange rots. -1 if some fresh orange is unreachable.

2 is rotten, 1 is fresh, 0 is empty. Rot spreads to the four edges each minute.

[[2,1,1],[1,1,0],[0,1,1]] -> 4
[[2,1,1],[0,1,1],[1,0,1]] -> -1
[[0,2]] -> 0
"""

import collections  
def oranges(grid):
    rows, cols = len(grid), len(grid[0])
    queue = collections.deque()
    fresh = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 1:
                fresh += 1
            elif grid[r][c] == 2:
                queue.append((r, c))
    minutes = 0
    while queue and fresh > 0:
        for _ in range(len(queue)):
            r, c = queue.popleft()
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                    grid[nr][nc] = 2
                    fresh -= 1
                    queue.append((nr, nc))
        minutes += 1
    return minutes if fresh == 0 else -1


if __name__ == "__main__":
    print(oranges([[2, 1, 1], [1, 1, 0], [0, 1, 1]]))
    print(oranges([[2, 1, 1], [0, 1, 1], [1, 0, 1]]))
    print(oranges([[0, 2]]))
