"""Map trajectory spans → token IDs with per-token ownership.

We tokenize the *full* concatenated transcript once (what the model will
see), then assign each token an owner from the character span it covers.

Why not tokenize each span alone and concat IDs? BPE merges can cross
span boundaries, so separate tokenization can disagree with the real
sequence. Offset mapping on the full string avoids that.

Tag splits are normal with Qwen, e.g. '</search>' → ['</', 'search', '>'].
All three tokens inherit the owner of the characters they cover.

Boundary rule: if a token's character range touches more than one span
(rare), the owner of the token's *first* covered character wins. Document
if we change this.

Loss eligibility uses the causal shift: logits at position i predict
token i+1. So loss_mask[i] is True iff owner[i+1] == 'policy'.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from .trajectory import Owner, Span, Trajectory

DEFAULT_TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
IGNORE_INDEX = -100


def labels_for_hf(owned: "OwnedSequence") -> list[int]:
    """HF CausalLM labels: labels[i] is the target for logits[i-1] after the
    internal shift. Train on predicting token i iff that token is policy-owned.
    """
    return [
        tok.token_id if tok.owner == "policy" else IGNORE_INDEX for tok in owned.tokens
    ]


@dataclass(frozen=True, slots=True)
class OwnedToken:
    index: int
    token_id: int
    token_str: str
    owner: Owner
    kind: str
    char_start: int
    char_end: int


@dataclass(frozen=True, slots=True)
class OwnedSequence:
    """Tokenized trajectory with ownership and shifted loss mask."""

    tokens: tuple[OwnedToken, ...]
    loss_mask: tuple[bool, ...]  # length len(tokens)-1; mask[i] → predict tokens[i+1]
    tokenizer_name: str

    @property
    def token_ids(self) -> list[int]:
        return [t.token_id for t in self.tokens]

    @property
    def owners(self) -> list[Owner]:
        return [t.owner for t in self.tokens]

    def eligible_target_count(self) -> int:
        return sum(self.loss_mask)

    def format_table(self, *, max_rows: int | None = None) -> str:
        header = (
            f"{'i':>4}  {'token':<16}  {'owner':<12}  {'kind':<16}  "
            f"{'loss_tgt':<8}  chars"
        )
        lines = [header, "-" * len(header)]
        rows = self.tokens if max_rows is None else self.tokens[:max_rows]
        for tok in rows:
            # This token is a loss target when predicted from position i-1.
            loss_tgt = tok.owner == "policy"
            piece = tok.token_str.replace("\n", "\\n")
            lines.append(
                f"{tok.index:4d}  {piece:<16}  {tok.owner:<12}  {tok.kind:<16}  "
                f"{'yes' if loss_tgt else 'no':<8}  [{tok.char_start},{tok.char_end})"
            )
        if max_rows is not None and len(self.tokens) > max_rows:
            lines.append(f"... ({len(self.tokens) - max_rows} more tokens)")
        lines.append("")
        lines.append(
            f"tokens={len(self.tokens)}  "
            f"loss_mask_positions={len(self.loss_mask)}  "
            f"eligible_targets={self.eligible_target_count()}"
        )
        return "\n".join(lines)


def _span_char_ranges(spans: Sequence[Span]) -> list[tuple[int, int, Span]]:
    ranges: list[tuple[int, int, Span]] = []
    cursor = 0
    for span in spans:
        start = cursor
        end = cursor + len(span.text)
        ranges.append((start, end, span))
        cursor = end
    return ranges


def _owner_at_char(ranges: Sequence[tuple[int, int, Span]], char_index: int) -> tuple[Owner, str]:
    for start, end, span in ranges:
        if start <= char_index < end:
            return span.owner, span.kind
    # Tokenizer may emit an offset at exactly len(text) for an empty trailing piece.
    if ranges and char_index == ranges[-1][1]:
        span = ranges[-1][2]
        return span.owner, span.kind
    raise IndexError(f"character offset {char_index} outside trajectory text")


def build_owned_sequence(
    traj: Trajectory,
    tokenizer: Any,
    *,
    tokenizer_name: str = DEFAULT_TOKENIZER_NAME,
) -> OwnedSequence:
    text = traj.text()
    ranges = _span_char_ranges(traj.spans)
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        return_attention_mask=False,
    )
    token_ids: list[int] = encoded["input_ids"]
    offsets: list[tuple[int, int]] = encoded["offset_mapping"]

    owned: list[OwnedToken] = []
    for i, (token_id, (start, end)) in enumerate(zip(token_ids, offsets, strict=True)):
        if end < start:
            raise ValueError(f"invalid offset mapping at {i}: {(start, end)}")
        # Empty offset (special / normalized gap): inherit previous owner if any.
        if start == end:
            if owned:
                owner, kind = owned[-1].owner, owned[-1].kind
            elif ranges:
                owner, kind = ranges[0][2].owner, ranges[0][2].kind
            else:
                raise ValueError("empty trajectory cannot be tokenized with ownership")
        else:
            owner, kind = _owner_at_char(ranges, start)
        token_str = tokenizer.convert_ids_to_tokens(token_id)
        owned.append(
            OwnedToken(
                index=i,
                token_id=token_id,
                token_str=token_str,
                owner=owner,
                kind=kind,
                char_start=start,
                char_end=end,
            )
        )

    # Causal shift: position i predicts token i+1.
    loss_mask = tuple(owned[i + 1].owner == "policy" for i in range(len(owned) - 1))
    return OwnedSequence(
        tokens=tuple(owned),
        loss_mask=loss_mask,
        tokenizer_name=tokenizer_name,
    )


def masked_mean_loss(per_position_loss: Sequence[float], loss_mask: Sequence[bool]) -> float:
    """Illustrative reduction: mean over eligible positions only.

    Excluded positions must not change the reduced objective when their
    per-position loss values change. Empty eligible sets raise — do not
    divide by zero.
    """
    if len(per_position_loss) != len(loss_mask):
        raise ValueError("per_position_loss and loss_mask must have the same length")
    total = 0.0
    count = 0
    for value, eligible in zip(per_position_loss, loss_mask, strict=True):
        if eligible:
            total += value
            count += 1
    if count == 0:
        raise ValueError("no eligible loss positions")
    return total / count


def load_tokenizer(name: str = DEFAULT_TOKENIZER_NAME, *, local_files_only: bool = True):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, local_files_only=local_files_only)


def _demo() -> None:
    from pathlib import Path

    from .corpus import Corpus
    from .index import LexicalIndex
    from .rollout import run_rollout
    from .scripted_policy import ScriptedPolicy

    root = Path(__file__).resolve().parents[2]
    index = LexicalIndex.from_corpus(Corpus.from_jsonl(root / "data" / "luma_corpus.jsonl"))
    traj = run_rollout(index, ScriptedPolicy.luma_transcript_1())
    tokenizer = load_tokenizer()
    owned = build_owned_sequence(traj, tokenizer)

    out_path = root / "experiments" / "luma_token_ownership.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = owned.format_table()
    out_path.write_text(table + "\n", encoding="utf-8")

    print(table)
    print(f"saved -> {out_path}")

    print("\n--- first information-region tokens (should all be environment / loss_tgt=no) ---")
    info = [t for t in owned.tokens if t.kind == "information"]
    for t in info[:15]:
        print(
            f"{t.index:4d}  {t.token_str!r:20}  owner={t.owner}  "
            f"loss_tgt={'yes' if t.owner == 'policy' else 'no'}"
        )


if __name__ == "__main__":
    _demo()
