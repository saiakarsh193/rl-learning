"""Tag: chasers and runners, each learning from the other.

Run data goes to data/tag/<model>/:

    self-play   two networks, one per side, both trained by PPO in the same games
"""
from . import world  # noqa: F401  registers the "tag" world

SCENARIO = {
    "title": "Tag",
    "summary": "Chasers hunt runners in an arena with places to hide. Each side has its own network and both "
               "learn at once, so every trick one side finds becomes the other's next problem.",
    "order": 4,
    "models": [
        {
            "key": "self-play", "name": "Self-play", "subtitle": "two sides, PPO against PPO",
            "description": "Two chasers share one network and five runners share another. Both learn from the same "
                           "games, against today's opponent and against older ones it kept.",
            "world": "tag", "learner": "self_play",
            "world_config": {},
            "learner_config": {"hidden": 16, "decide_every": 3, "rollout": 128, "lr": 0.0007, "reward_scale": 5,
                               "crash_penalty": 4, "entropy": 0.0, "init_std": 0.6},
            "stop": {"max_rounds": 300, "when_solved": False, "patience": 0},
            "snapshot_every": 20, "seed": 1, "speed": 1,
        },
    ],
}
