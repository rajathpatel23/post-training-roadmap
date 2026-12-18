"""Shared experiment contracts, independent of model dependencies."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from .eval_set import DATA_DIR, assert_gold_not_in_prompt, load_examples
from .reward_demo import score_conditions


def training_reward(traj, gold, mode: str, weight: float) -> tuple[float, dict]:
    if mode not in {'outcome', 'outcome_format'}:
        raise ValueError('unknown reward mode')
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('format weight must be in [0, 1]')
    scores = score_conditions(traj, gold, format_weight=weight, retrieval_weight=0)
    return (scores.outcome_only if mode == 'outcome' else scores.outcome_format), {
        'correctness': scores.correctness, 'format_valid': scores.format_valid,
    }


def load_splits(train_path: Path, eval_path: Path):
    train, evaluation = load_examples(train_path), load_examples(eval_path)
    if not train or not evaluation:
        raise ValueError('train and evaluation must be nonempty')
    for rows, split in ((train, 'train'), (evaluation, 'eval')):
        if any(e.split != split for e in rows):
            raise ValueError(f'expected {split} split labels')
        if len({e.example_id for e in rows}) != len(rows):
            raise ValueError('duplicate example IDs')
        for e in rows:
            assert_gold_not_in_prompt(e)
    # A corpus is the unit of separation: no world can appear on both sides.
    for attr in ('example_id', 'question', 'corpus'):
        if {getattr(e, attr) for e in train} & {getattr(e, attr) for e in evaluation}:
            raise ValueError(f'train/eval overlap: {attr}')
    legacy = load_examples(DATA_DIR / 'train_luma.jsonl') + load_examples(DATA_DIR / 'eval_holdout.jsonl')
    if {e.question for e in evaluation} & {e.question for e in legacy}:
        raise ValueError('evaluation contains legacy training-exposed questions')
    return train, evaluation


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_fingerprint(path: Path) -> dict:
    files = ['adapter_config.json', 'adapter_model.safetensors']
    files += [p.name for p in sorted(path.glob('tokenizer*')) if p.is_file()]
    if (path / 'chat_template.jinja').exists():
        files.append('chat_template.jinja')
    return {name: file_hash(path / name) for name in files}


def evaluate(policy, examples, *, max_actions: int):
    from .eval_set import load_corpus_index, score_example
    from .rollout import run_rollout
    rows = []
    previous = policy.temperature
    policy.temperature = 0.0
    try:
        for example in examples:
            traj = run_rollout(load_corpus_index(example.corpus), policy,
                               question=example.question, max_actions=max_actions)
            result = score_example(traj, example)
            _, diagnostic = training_reward(traj, example.gold, 'outcome', 0.2)
            rows.append({'example_id': example.example_id, **diagnostic,
                         'search_calls': result.diagnostics['search_count'],
                         'termination': traj.termination_reason,
                         'trajectory': traj.to_dict()})
    finally:
        policy.temperature = previous
    n = len(rows)
    return {'count': n, 'accuracy': sum(r['correctness'] for r in rows) / n,
            'format_valid_rate': sum(r['format_valid'] for r in rows) / n,
            'mean_search_calls': sum(r['search_calls'] for r in rows) / n,
            'failure_rate': sum(r['termination'] != 'answer' for r in rows) / n,
            'cases': rows}
