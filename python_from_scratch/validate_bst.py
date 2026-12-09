"""A binary tree is a BST when every node sits strictly inside
the range inherited from its ancestors.

      5
     / \
    1   6
       / \
      3   7

3 is less than its parent 6, and 3 is also less than 5.
"""


class TreeNode:
    def __init__(self, val, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


def is_bst(root):
    def dfs(node, min_val, max_val):
        if node is None:
            return True
        if node.val <= min_val or node.val >= max_val:
            return False
        return dfs(node.left, min_val, node.val) and dfs(node.right, node.val, max_val)
    return dfs(root, float('-inf'), float('inf'))


if __name__ == "__main__":
    print(is_bst(TreeNode(2, TreeNode(1), TreeNode(3))))
    print(is_bst(TreeNode(5, TreeNode(1), TreeNode(6, TreeNode(3), TreeNode(7)))))
    print(is_bst(None))
