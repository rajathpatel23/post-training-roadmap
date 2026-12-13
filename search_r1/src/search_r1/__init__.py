"""Search-R1 learning lab: environment first, then masking, reward, and GRPO."""

from .corpus import Corpus, Document
from .index import LexicalIndex
from .eval_set import Example, load_holdout, score_example
from .model_policy import HFModelPolicy
from .ownership import OwnedSequence, build_owned_sequence, load_tokenizer
from .protocol import make_prompt, render_hits
from .retrieve import Hit, retrieve
from .reward import RewardResult, score_answer_text, score_trajectory
from .rollout import run_rollout
from .scripted_policy import ScriptedPolicy
from .trajectory import Span, Trajectory

__all__ = [
    "Corpus",
    "Document",
    "Example",
    "HFModelPolicy",
    "Hit",
    "LexicalIndex",
    "OwnedSequence",
    "RewardResult",
    "ScriptedPolicy",
    "Span",
    "Trajectory",
    "build_owned_sequence",
    "load_holdout",
    "load_tokenizer",
    "make_prompt",
    "render_hits",
    "retrieve",
    "run_rollout",
    "score_answer_text",
    "score_example",
    "score_trajectory",
]
