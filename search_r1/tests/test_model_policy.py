import torch
from transformers import AutoTokenizer

from search_r1.model_policy import DEFAULT_MODEL_NAME, StopOnStrings
from search_r1.protocol import ANSWER_CLOSE, SEARCH_CLOSE


def test_stop_on_search_close_with_qwen_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME, local_files_only=True)
    stopper = StopOnStrings(tokenizer, (SEARCH_CLOSE, ANSWER_CLOSE))
    prefix = tokenizer.encode("hello ", add_special_tokens=False)
    stop_ids = tokenizer.encode(SEARCH_CLOSE, add_special_tokens=False)
    ids = torch.tensor([prefix + stop_ids], dtype=torch.long)
    assert stopper(ids, scores=None) is True


def test_stop_on_answer_close_with_qwen_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME, local_files_only=True)
    stopper = StopOnStrings(tokenizer, (SEARCH_CLOSE, ANSWER_CLOSE))
    prefix = tokenizer.encode("city ", add_special_tokens=False)
    stop_ids = tokenizer.encode(ANSWER_CLOSE, add_special_tokens=False)
    ids = torch.tensor([prefix + stop_ids], dtype=torch.long)
    assert stopper(ids, scores=None) is True


def test_does_not_stop_without_suffix():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME, local_files_only=True)
    stopper = StopOnStrings(tokenizer, (SEARCH_CLOSE, ANSWER_CLOSE))
    ids = torch.tensor(
        [tokenizer.encode("still thinking", add_special_tokens=False)],
        dtype=torch.long,
    )
    assert stopper(ids, scores=None) is False
