from pathlib import Path
import json

import pytest

from search_r1.compare_rewards import ROOT, build_plan
from search_r1.eval_set import DATA_DIR, load_corpus_index
from search_r1.experiment import load_splits, training_reward
from search_r1.scripted_policy import make_trace
from search_r1.retrieve import retrieve


def test_reward_mode_changes_actual_training_signal():
    traj = make_trace('city', 'Orin', 'wrong')
    assert training_reward(traj, ('Orin',), 'outcome', .2)[0] == 0
    assert training_reward(traj, ('Orin',), 'outcome_format', .2)[0] == .2
    with pytest.raises(ValueError):
        training_reward(traj, ('Orin',), 'unknown', .2)


def test_split_isolation_and_both_hops_retrievable():
    train, evaluation = load_splits(DATA_DIR / 'reward_train.jsonl', DATA_DIR / 'reward_eval.jsonl')
    assert len(train) == 6 and len(evaluation) == 4
    for example in train + evaluation:
        index = load_corpus_index(example.corpus)
        item = example.question.split("inventor of the ")[1].removesuffix(" from?")
        first = retrieve(index, item)[0]
        inventor = first.text.removeprefix('The ').split('invented by ')[1].rstrip('.')
        second = retrieve(index, inventor + ' city')[0]
        assert example.gold[0] in second.text


def test_overlap_rejected(tmp_path):
    source = DATA_DIR / 'reward_train.jsonl'
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    for row in rows:
        row['split'] = 'eval'
    evaluation = tmp_path / 'eval.jsonl'
    evaluation.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    with pytest.raises(ValueError, match='overlap'):
        load_splits(source, evaluation)


def test_plan_has_same_input_and_separate_outputs(tmp_path):
    adapter = tmp_path / 'source'
    adapter.mkdir()
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        (adapter / name).write_text('fixture')
    plan = build_plan(adapter, tmp_path / 'run')
    left, right = plan['commands']
    def arg(command, flag):
        return command[command.index(flag)+1]
    for flag in ('--adapter', '--seed', '--train-data', '--eval-data', '--steps', '--temperature'):
        assert arg(left, flag) == arg(right, flag)
    assert arg(left, '--output-dir') != arg(right, '--output-dir')
    assert arg(left, '--reward-mode') == 'outcome'
    assert arg(right, '--reward-mode') == 'outcome_format'
    assert len(plan['starting_adapter_hashes']) == 2
    with pytest.raises(ValueError, match='separate'):
        build_plan(adapter, adapter)


def test_evaluation_uses_fresh_questions_and_restores_sampling():
    from search_r1.experiment import evaluate
    from search_r1.scripted_policy import ScriptedPolicy
    _, examples = load_splits(DATA_DIR / 'reward_train.jsonl', DATA_DIR / 'reward_eval.jsonl')
    ex = examples[0]
    policy = ScriptedPolicy((
        '<think>Find inventor.</think><search>Glimmer bell</search>',
        '<think>Find city.</think><search>Neri Birch city</search>',
        '<think>Use evidence.</think><answer>Cavren</answer>',
    ))
    policy.temperature = 1.0
    report = evaluate(policy, [ex], max_actions=3)
    assert report['accuracy'] == 1
    assert report['format_valid_rate'] == 1
    assert report['mean_search_calls'] == 2
    assert report['cases'][0]['example_id'] == ex.example_id
    assert policy.temperature == 1.0
