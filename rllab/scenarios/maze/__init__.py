"""Maze: explorers learn their way out of a gridworld maze with a Q-table."""
from . import world  # noqa: F401  registers the "maze" world

SCENARIO = {
    "title": "Maze",
    "summary": "Explorers share one Q-table and learn the way out of a maze, then face mazes they've never seen.",
    "order": 1,
    # Each model is one learner on this world, with its own run data in data/maze/<key>/.
    "models": [
        {
            "key": "q-learning", "name": "Q-learning", "subtitle": "a shared Q-table",
            "description": "Four explorers share one Q-table and learn the way out of a maze. "
                           "Then the test: four mazes they have never seen.",
            "world": "maze", "learner": "q_learning",
            "world_config": {"size": 6, "train_mazes": 1, "test_mazes": 4},
            "learner_config": {"explorers": 4},
            "stop": {"max_rounds": 3000, "when_solved": True}, "seed": 1, "speed": 4,
        },
    ],
}
