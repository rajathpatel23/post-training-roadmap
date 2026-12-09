"""Lowest common ancestor in a BST.

Both values are in the tree. The LCA is the deepest node whose
subtree contains both. A node is an ancestor of itself.

      6
     / \
    2   8
   / \\   \\
  0   4   9
     / \\
    3   5

lca(2, 8) -> 6    # they split here
lca(2, 4) -> 2    # 2 is an ancestor of 4
lca(3, 5) -> 4    # they split at 4
"""


class TreeNode:
    def __init__(self, val, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


def lca(root, p, q):
    if root.val > p and root.val > q:
        return lca(root.left, p, q)
    if root.val < p and root.val < q:
        return lca(root.right, p, q)
    return root


if __name__ == "__main__":
    root = TreeNode(
        6,
        TreeNode(2, TreeNode(0), TreeNode(4, TreeNode(3), TreeNode(5))),
        TreeNode(8, None, TreeNode(9)),
    )
    print(lca(root, 2, 8).val)
    print(lca(root, 2, 4).val)
    print(lca(root, 3, 5).val)
