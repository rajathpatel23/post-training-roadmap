r"""Lowest common ancestor in a binary tree. The tree is not a BST.

Both nodes are in the tree. The LCA is the deepest node whose
subtree contains both. A node is an ancestor of itself.

      3
     / \
    5   1
   / \   \
  6   2   8
     / \
    7   4

lca(5, 1) -> 3
lca(5, 4) -> 5
lca(6, 4) -> 5
lca(7, 8) -> 3
"""


class TreeNode:
    def __init__(self, val, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


def lca(root, p, q):
    if root is None or root is p or root is q:
        return root
    left = lca(root.left, p, q)
    right = lca(root.right, p, q)
    if left is not None and right is not None:
        return root
    if left is not None:
        return left
    return right


if __name__ == "__main__":
    n7 = TreeNode(7)
    n4 = TreeNode(4)
    n2 = TreeNode(2, n7, n4)
    n6 = TreeNode(6)
    n5 = TreeNode(5, n6, n2)
    n8 = TreeNode(8)
    n1 = TreeNode(1, None, n8)
    root = TreeNode(3, n5, n1)
    print(lca(root, n5, n1).val)
    print(lca(root, n5, n4).val)
    print(lca(root, n6, n4).val)
    print(lca(root, n7, n8).val)
