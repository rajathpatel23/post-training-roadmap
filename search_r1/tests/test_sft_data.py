from transformers import AutoTokenizer

from search_r1.eval_set import load_corpus_index, load_examples
from search_r1.model_policy import DEFAULT_MODEL_NAME
from search_r1.ownership import IGNORE_INDEX, build_owned_sequence
from search_r1.rollout import run_rollout
from search_r1.scripted_policy import ScriptedPolicy
from search_r1.sft_data import example_to_sft, trajectory_with_chat_prompt


def test_sft_labels_mask_environment_and_prompt():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_NAME, local_files_only=True)
    train = load_examples(
        __import__("pathlib").Path(__file__).resolve().parents[1] / "data" / "train_luma.jsonl"
    )[0]
    traj = run_rollout(
        load_corpus_index("luma"),
        ScriptedPolicy.luma_transcript_1(),
        question=train.question,
    )
    sft = example_to_sft(traj, train, tokenizer)
    chat_traj = trajectory_with_chat_prompt(traj, tokenizer, train.question)
    owned = build_owned_sequence(chat_traj, tokenizer)

    assert len(sft.input_ids) == len(owned.tokens) == len(sft.labels)
    assert sft.n_policy_targets > 0
    for tok, label in zip(owned.tokens, sft.labels, strict=True):
        if tok.owner == "policy":
            assert label == tok.token_id
        else:
            assert label == IGNORE_INDEX
