"""Self-driving cars: cars with distance sensors and tiny neural networks learn to drive.

Two models learn the same task in different ways, each with its own run data in
data/self-driving-cars/<model>/:

    neuroevolution   a population of networks, bred generation by generation
    ppo              one shared network, trained by reinforcement learning
"""
from . import world  # noqa: F401  registers the "track" world

# The training plan's three stages are the world's own defaults. Obstacles are off until a run
# switches them on in its settings.
_TRACKS = {"sensors": "16"}

SCENARIO = {
    "title": "Self-driving cars",
    "summary": "Cars learn to drive two ways, by evolution and by reinforcement learning, then race F1-style "
               "circuits they've never seen, against each other and against you.",
    "order": 2,
    # Race saved models from any of its models, and drive one yourself. It opens on this track:
    # big, twisty, and with a near-U-turn right-hander (166°) sharper than any training corner.
    "sandbox": {"map": "circuit 7673 · size 2, corners 16"},
    "models": [
        {
            "key": "neuroevolution", "name": "Neuroevolution", "subtitle": "50 networks, bred",
            "description": "50 cars, each with its own tiny neural network, learn to drive by natural "
                           "selection: the best have children, mixed and mutated. 70 generations in three stages, "
                           "from flowing loops to big circuits, then tested on 5 circuits they've never seen.",
            "world": "track", "learner": "neuroevolution",
            "world_config": _TRACKS, "learner_config": {"population": 50},
            "stop": {"max_rounds": 70, "when_solved": False, "patience": 0},
            "snapshot_every": 10, "check_every": 5, "seed": 1, "speed": 1,
        },
        {
            "key": "ppo", "name": "PPO", "subtitle": "one network, reinforcement learning",
            "description": "50 cars share one neural network and learn as they drive: every few seconds, "
                           "the actions that went better than expected get more likely. Same tracks as "
                           "Neuroevolution, so the two can be compared and raced.",
            "world": "track", "learner": "ppo",
            "world_config": _TRACKS, "learner_config": {"agents": 50},
            "stop": {"max_rounds": 70, "when_solved": False, "patience": 0},
            "snapshot_every": 5, "check_every": 5, "seed": 1, "speed": 1,
        },
    ],
}
