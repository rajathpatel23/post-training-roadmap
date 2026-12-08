"""Count islands. "1" is land, "0" is water. Edges connect, diagonals do not.

11110
11010
11000
00000
-> 1

11000
11000
00100
00011
-> 3
"""


def num_islands(grid):
    if not grid:
        return 0
    row, col = len(grid), len(grid[0])
 
    def dfs(r, c):
        if r < 0 or c < 0 or r >= row or c >= col or grid[r][c] == '0':
            return
        grid[r][c] = '0'
        dfs(r + 1, c)
        dfs(r - 1, c)
        dfs(r, c + 1)
        dfs(r, c - 1)
    count = 0
    for r in range(row):
        for c in range(col):
            if grid[r][c] == '1':
                dfs(r, c)
                count += 1
    return count


if __name__ == "__main__":
    one = [
        list("11110"),
        list("11010"),
        list("11000"),
        list("00000"),
    ]
    three = [
        list("11000"),
        list("11000"),
        list("00100"),
        list("00011"),
    ]
    print(num_islands(one))
    print(num_islands(three))
    print(num_islands([]))
