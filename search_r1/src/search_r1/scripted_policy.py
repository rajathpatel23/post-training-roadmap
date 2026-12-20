"""Scripted policy for the Luma compass world.

Not learning — a fixed sequence of policy actions that drives the
environment. Each call returns the next policy span text. The environment
inserts <information> between search actions.
"""

from __future__ import annotations

from .trajectory import Span, Trajectory

# Happy path: worked_trajectory.md transcript 1. Information spans are NOT
# included here — retrieve + render_hits produces them.
LUMA_TRANSCRIPT_1_ACTIONS = (
    "<think>I need the inventor of the Luma compass, then that person's city.</think>\n"
    "<search>Luma compass inventor</search>\n",
    "<think>The inventor is Mira Vale. I still need Mira Vale's city.</think>\n"
    "<search>Mira Vale city</search>\n",
    "<think>Mira Vale is from Orin, so the city is Orin.</think>\n"
    "<answer>Orin</answer>\n",
)

# Search that matches nothing → environment still appends an observation.
EMPTY_RESULT_ACTIONS = (
    "<think>I will search for something absent from the corpus.</think>\n"
    "<search>completely unrelated query xyz</search>\n",
    "<think>No evidence. I will guess Orin.</think>\n"
    "<answer>Orin</answer>\n",
)

# No </search> and no </answer> → environment rethink cue, then a real answer.
MALFORMED_THEN_ANSWER_ACTIONS = (
    "<think>I will just say the city without protocol tags.</think>\n"
    "Orin\n",
    "<think>Retrying with the answer format.</think>\n"
    "<answer>Orin</answer>\n",
)

# Four searches, no answer — exhausts default max_actions=4.
BUDGET_EXHAUST_ACTIONS = (
    "<think>search 1</think>\n<search>Luma compass inventor</search>\n",
    "<think>search 2</think>\n<search>Mira Vale city</search>\n",
    "<think>search 3</think>\n<search>Luma compass inventor</search>\n",
    "<think>search 4</think>\n<search>Mira Vale city</search>\n",
)

# Holdout scripted gold paths (queries tuned for exact-overlap retrieval).
NOX_HARBOR_ACTIONS = (
    "<think>I need the builder of the Nox lantern, then that person's harbor.</think>\n"
    "<search>Nox lantern</search>\n",
    "<think>The builder is Kael Thorn. I need Kael Thorn's harbor.</think>\n"
    "<search>Kael Thorn harbor</search>\n",
    "<think>Kael Thorn is from the harbor of Veld.</think>\n"
    "<answer>Veld</answer>\n",
)

CODEX_GUILD_ACTIONS = (
    "<think>I need the guild that wrote the Codex of Glass.</think>\n"
    "<search>Codex of Glass</search>\n",
    "<think>The Codex of Glass was written by the Amber Quill guild.</think>\n"
    "<answer>Amber Quill</answer>\n",
)

SABLE_METAL_ACTIONS = (
    "<think>I need who forged the Sable spear, then what metal tips it.</think>\n"
    "<search>Sable spear</search>\n",
    "<think>Ryn Hale forged it. I need the tip metal.</think>\n"
    "<search>Ryn Hale iron</search>\n",
    "<think>Ryn Hale tips spears with cold iron.</think>\n"
    "<answer>cold iron</answer>\n",
)


def make_trace(query: str, passage: str, answer: str, *, formatted: bool = True) -> Trajectory:
    """One search, one observation, one answer; built directly, no retrieval."""
    return Trajectory(spans=[
        Span("policy_action", "policy", f"<think>Find evidence.</think><search>{query}</search>"),
        Span("information", "environment", f"<information>{passage}</information>"),
        Span("policy_action", "policy",
             ("<think>Use the evidence.</think>" if formatted else "")
             + f"<answer>{answer}</answer>"),
    ], terminated=True, termination_reason="answer")


class ScriptedPolicy:
    def __init__(self, actions: tuple[str, ...] = LUMA_TRANSCRIPT_1_ACTIONS):
        self._actions = actions
        self._step = 0

    @classmethod
    def luma_transcript_1(cls) -> ScriptedPolicy:
        return cls(LUMA_TRANSCRIPT_1_ACTIONS)

    @classmethod
    def empty_result(cls) -> ScriptedPolicy:
        return cls(EMPTY_RESULT_ACTIONS)

    @classmethod
    def malformed_then_answer(cls) -> ScriptedPolicy:
        return cls(MALFORMED_THEN_ANSWER_ACTIONS)

    @classmethod
    def budget_exhaust(cls) -> ScriptedPolicy:
        return cls(BUDGET_EXHAUST_ACTIONS)

    @classmethod
    def nox_harbor(cls) -> ScriptedPolicy:
        return cls(NOX_HARBOR_ACTIONS)

    @classmethod
    def codex_guild(cls) -> ScriptedPolicy:
        return cls(CODEX_GUILD_ACTIONS)

    @classmethod
    def sable_metal(cls) -> ScriptedPolicy:
        return cls(SABLE_METAL_ACTIONS)

    @property
    def step(self) -> int:
        return self._step

    def reset(self) -> None:
        self._step = 0

    def act(self, transcript_text: str) -> str:
        """Return the next scripted policy action.

        transcript_text is accepted so this matches the later model-policy
        interface (condition on full context). The script ignores it.
        """
        del transcript_text
        if self._step >= len(self._actions):
            raise RuntimeError("scripted policy has no more actions")
        action = self._actions[self._step]
        self._step += 1
        return action
