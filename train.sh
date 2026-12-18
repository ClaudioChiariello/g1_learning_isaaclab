#!/usr/bin/env bash
# Train the G1 walking task with the transformer actor.
# The task is registered through the "isaaclab.tasks" entry point in pyproject.toml,
# so no --external_callback is needed. Extra arguments are passed through, e.g.:
#   ./train.sh --num_envs 64 --max_iterations 10
isaaclab train \
    --rl_library rsl_rl \
    --task IsaacTutorial-Attention-Contact-G1 \
    "$@"
