"""RL Lab: a visualization-first reinforcement learning playground.

core/          shared by every scenario
  base.py        the plugin contract: World, Learner, Param, spaces, registry
  project.py     projects: training loop, checkpoints, snapshots, evaluation
  server.py      FastAPI app streaming open projects to the browser
  learners/      algorithms any scenario can use, one file per family
  chapter.md     the overview chapter: how the lab works, linking every scenario
scenarios/     one self-contained folder per scenario (racing, maze, ...):
               its world(s), its chapter, and the projects it defines

Run data lives outside the code, in data/<scenario>/<model>/<run>/.
"""
