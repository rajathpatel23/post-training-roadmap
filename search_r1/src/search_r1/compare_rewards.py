"""Plan or run two independent continuations from one saved adapter.

Default is a dry run. --execute runs both conditions sequentially, each loading
fresh policy/reference weights and resetting its seed and optimizer.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .eval_set import CORPUS_FILES
from .experiment import adapter_fingerprint, file_hash, load_splits

ROOT = Path(__file__).resolve().parents[2]


def build_plan(adapter: Path, output: Path, *, seed: int = 42, steps: int = 6,
               group_size: int = 4, format_weight: float = 0.2) -> dict:
    adapter, output = adapter.resolve(), output.resolve()
    if steps < 1 or group_size < 2 or not 0 < format_weight < 1:
        raise ValueError('positive steps, group-size >= 2 and 0 < format-weight < 1 required')
    if output == adapter or output in adapter.parents or adapter in output.parents:
        raise ValueError('output must be separate from input adapter')
    train_path, eval_path = ROOT / 'data/reward_train.jsonl', ROOT / 'data/reward_eval.jsonl'
    train, evaluation = load_splits(train_path, eval_path)
    source_paths = sorted(Path(__file__).parent.glob('*.py'))
    data_paths = [train_path, eval_path, *[CORPUS_FILES[c] for c in sorted({e.corpus for e in train + evaluation})]]
    commands = []
    for mode in ('outcome', 'outcome_format'):
        commands.append([sys.executable, '-m', 'search_r1.train_grpo',
                         '--adapter', str(adapter), '--output-dir', str(output / mode),
                         '--train-data', str(train_path), '--eval-data', str(eval_path),
                         '--reward-mode', mode, '--format-weight', str(format_weight),
                         '--seed', str(seed), '--steps', str(steps),
                         '--group-size', str(group_size), '--temperature', '1.0',
                         '--max-actions', '3', '--max-new-tokens', '128'])
    return {'kind': 'matched_checkpoint_reward_comparison',
            'starting_adapter': str(adapter), 'starting_adapter_hashes': adapter_fingerprint(adapter),
            'seed': seed, 'steps': steps, 'group_size': group_size,
            'train_count': len(train), 'eval_count': len(evaluation),
            'data_hashes': {str(p): file_hash(p) for p in data_paths},
            'source_hashes': {str(p): file_hash(p) for p in source_paths},
            'commands': commands,
            'limitations': ['Tiny synthetic feasibility set; not a benchmark reproduction.',
                            'Local strict format validator differs from Appendix C.',
                            'Prior adapter already received SFT and RL; tests continued training.']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--adapter', type=Path, default=ROOT / 'experiments/grpo/adapter')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--group-size', type=int, default=4)
    parser.add_argument('--format-weight', type=float, default=0.2)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    plan = build_plan(args.adapter, output, seed=args.seed, steps=args.steps,
                      group_size=args.group_size, format_weight=args.format_weight)
    if output.exists():
        parser.error('output directory already exists; choose a new run directory')
    print(json.dumps(plan, indent=2))
    if not args.execute:
        print('Dry run only. Add --execute to train both conditions.')
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    for command in plan['commands']:
        if adapter_fingerprint(args.adapter.resolve()) != plan['starting_adapter_hashes']:
            raise RuntimeError('starting adapter changed')
        subprocess.run(command, check=True)
    summaries = {}
    for mode in ('outcome', 'outcome_format'):
        meta = json.loads((output / mode / 'train_meta.json').read_text())
        if meta['starting_adapter_hashes'] != plan['starting_adapter_hashes']:
            raise RuntimeError('conditions did not start from the same weights')
        summaries[mode] = {stage: {k: v for k, v in meta[stage].items() if k != 'cases'}
                           for stage in ('initial_evaluation', 'final_evaluation')}
    (output / 'comparison.json').write_text(json.dumps(summaries, indent=2) + '\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()
