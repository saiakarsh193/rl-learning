"""Muscle walkers: a 2D body of bones and muscles learns to walk.

Run data goes to data/muscle-walkers/<model>/:

    ppo              one shared network controls a human's muscles, trained by reinforcement learning
    ppo-dog          the same learner with a dog's body: four legs, a different gait
    neuroevolution   a population of networks for the human body, bred generation by generation
"""
from . import world  # noqa: F401  registers the "walker" world

# Muscles need a new decision every 1/15 s, and a network big enough to coordinate a dozen of them
_PPO = {"agents": 50, "hidden": 32, "decide_every": 2, "rollout": 32, "lr": 0.0007, "reward_scale": 10,
        "crash_penalty": 5, "entropy": 0.0, "init_std": 0.5}

SCENARIO = {
    "title": "Muscle walkers",
    "summary": "A 2D body of bones and muscles learns to walk. The networks only decide how hard each muscle "
               "pulls; standing, stepping and balance they have to find for themselves.",
    "order": 3,
    "models": [
        {
            "key": "ppo", "name": "PPO", "subtitle": "a human, reinforcement learning",
            "description": "50 humans with 12 muscles each share one neural network. It learns from every step "
                           "which pulls went better than expected: first not to fall, then to walk.",
            "world": "walker", "learner": "ppo",
            "world_config": {"body": "human"}, "learner_config": _PPO,
            "stop": {"max_rounds": 200, "when_solved": False, "patience": 0},
            "snapshot_every": 10, "check_every": 5, "seed": 1, "speed": 1,
        },
        {
            "key": "ppo-dog", "name": "PPO dog", "subtitle": "a dog, reinforcement learning",
            "description": "The same learner with four legs and 16 muscles. Standing is easy here; the "
                           "question is which order to move the legs in.",
            "world": "walker", "learner": "ppo",
            "world_config": {"body": "dog"}, "learner_config": _PPO,
            "stop": {"max_rounds": 150, "when_solved": False, "patience": 0},
            "snapshot_every": 10, "check_every": 5, "seed": 2, "speed": 1,
        },
        {
            "key": "neuroevolution", "name": "Neuroevolution", "subtitle": "a human, 150 networks, bred",
            "description": "150 humans, each with its own network. The ones that get furthest before falling "
                           "have children, mixed and mutated. More down to luck than PPO here: some seeds never get past lunging.",
            "world": "walker", "learner": "neuroevolution",
            # No points for just staying up: evolution takes them and never leaves the spot
            "world_config": {"body": "human", "upright": 0.0},
            "learner_config": {"population": 150, "hidden": 12, "mutation_rate": 0.1, "mutation_size": 0.3},
            "stop": {"max_rounds": 300, "when_solved": False, "patience": 0},
            "snapshot_every": 20, "check_every": 5, "seed": 3, "speed": 1,
        },
    ],
}
