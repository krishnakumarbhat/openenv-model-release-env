"""Tests for rewards, episode end and the baseline runner."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import inference
from models import ModelReleaseAction
from server.model_release_env_environment import TASKS, ModelReleaseEnvironment


def decide(value):
    return ModelReleaseAction(action_type="set_decision", value=value)


SUBMIT = ModelReleaseAction(action_type="submit")


def play(task, actions, **options):
    env = ModelReleaseEnvironment(**options)
    env.reset(task_name=task)
    steps = [env.step(action) for action in actions]
    return sum(step.reward for step in steps), steps


@pytest.mark.parametrize("task", sorted(TASKS))
def test_scripted_answers_solve_every_task(task):
    plan = [ModelReleaseAction(**step) for step in inference.HEURISTIC_PLANS[task]]
    total, steps = play(task, plan)
    assert steps[-1].done and steps[-1].score == 1.0
    # 3 documents, 4 repaired checks and the final score
    assert total == pytest.approx(3 * 0.04 + 1.0 + 1.0)


def test_switching_back_and_forth_earns_nothing():
    direct, _ = play("card_completion_easy", [decide("beta"), SUBMIT])
    switching, _ = play("card_completion_easy", [decide("beta"), decide("public")] * 3 + [decide("beta"), SUBMIT])
    assert switching == pytest.approx(direct)


def test_steps_after_the_end_earn_nothing():
    once, _ = play("card_completion_easy", [decide("beta"), SUBMIT])
    often, steps = play("card_completion_easy", [decide("beta")] + [SUBMIT] * 5)
    assert often == pytest.approx(once)
    assert steps[-1].done and "over" in steps[-1].last_action_error


def test_step_limit_of_the_constructor_is_used():
    look = ModelReleaseAction(action_type="inspect", target="risk_note")
    _, steps = play("card_completion_easy", [look, look], max_steps=2)
    assert [step.done for step in steps] == [False, True]


def test_unknown_task_is_an_error():
    with pytest.raises(ValueError, match="unknown task"):
        ModelReleaseEnvironment().reset(task_name="card_completion_esay")


def test_unusable_model_reply_gets_no_help_from_the_answer_key(monkeypatch):
    def broken(*args):
        raise ValueError("No JSON object found in model response")

    monkeypatch.setattr(inference, "_model_action", broken)
    env = ModelReleaseEnvironment()
    seen = env.reset(task_name="launch_gate_hard")
    for step_index in range(8):
        seen = env.step(inference._next_action(object(), "launch_gate_hard", seen, step_index))
    assert seen.done and seen.score == 0.0
