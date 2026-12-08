"""Longest substring with no repeated character.

"abcabcbb" -> 3  ("abc")
"bbbbb"    -> 1
"pwwkew"   -> 3  ("wke")
""         -> 0

last[ch] is the most recent index of that character.
The window is s[left:right], and left only moves forward.
"""


import collections


def longest_unique(s):
    char_dict = collections.defaultdict(int)
    left = 0
    right = 0
    max_length = 0
    while right < len(s):
        char = s[right]
        char_dict[char] +=1
        while char_dict[char] > 1:
            left_char = s[left]
            char_dict[left_char] -= 1
            left += 1
        max_length = max(max_length, right - left + 1)  
        right += 1
    return max_length


if __name__ == "__main__":
    print(longest_unique("abcabcbb"))
    print(longest_unique("bbbbb"))
    print(longest_unique("pwwkew"))
    print(longest_unique(""))
