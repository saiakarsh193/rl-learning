"""Scenarios: one folder each, discovered automatically.

A scenario folder holds everything specific to it:
    __init__.py   imports its world module(s) and defines SCENARIO (title,
                  summary, order, and the projects it offers)
    world.py      the world(s): @register_world classes
    chapter.md    its chapter: what the projects show and where in the code

Its frontend view lives in frontend/src/scenarios/<same name>/.
"""
