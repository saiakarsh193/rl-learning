---
title: Tag
summary: Chasers hunt runners in an arena full of crates and pillars. Both sides learn at once, so each one's progress is the other's next problem.
---

# Tag

**The project:** a team of chasers and a team of runners in a walled arena. A chaser that
touches a runner catches it, and that runner is out. The game ends when everyone is caught or the
time is up. Both teams start out knowing nothing, and both learn from the same games.

It's the lab's first project where what you're up against is learning too. This chapter is
about the game; how two sides learn from each other has its own: [Self-play](../../core/learners/self_play.md).

## The game

- **Everyone has the same kind of body.** It turns, and it runs in the direction it faces, or slowly backwards. So
  changing direction takes a moment, and that moment is where games are won.
- **The two sides are matched, not equal.** There are more runners than chasers. Both have the same top speed, and
  runners turn faster, so a chaser that only follows never arrives. It has to cut a corner, trap its runner against a wall,
  or come from the other side of its teammate.
- **Crates and pillars block the way and the view.** The gaps are always wide enough to run through.
- **Teammates bump.** Chasers can't all squeeze into one spot, so running in a clump wastes players.

Chasers start together at a random spot, and runners start anywhere at least 8 m away.

## What a player senses

![A chaser in an arena. Eight short lines feel for walls and crates around it. Dashed lines lead to the runners it can see; another runner is hidden behind a crate, so there is no line to it.](images/senses.svg)

Twenty numbers, all from the player's own point of view:

| Inputs | What they are |
|---|---|
| **walls** (8) | how close the nearest wall, crate or pillar is in eight directions, within 8 m |
| **nearest rival** (5) | how near it is, which way (ahead or behind, left or right), and which way it's moving |
| **second rival** (3) | how near, and which way |
| **nearest teammate** (3) | how near, and which way |
| **own speed** (1) | |

**A rival that's out of sight is all zeros.** Sight ends at a certain distance and never goes through a crate.
So hiding really works, and a chaser that loses sight of everyone has to go looking. The networks have no memory: once a
runner is behind a crate, the chaser doesn't know it was ever there.

There are two outputs: **turn** and **run**.

## The score

| Side | Earns | Loses |
|---|---|---|
| **Runner** | a little for every moment it's free, 1 point for a whole game | being caught costs extra, but only in what the network learns from |
| **Chaser** | 1 point per catch, part to the one that made it and part shared by the team | |

**Why share the point?** Say one chaser drives a runner into a corner and another one tags it. If only the
tagger is paid, driving is worthless and nobody learns to do it. If the point is shared equally, a
chaser that stands still earns as much as the others. *Shared credit* sets the mix.

A game's result is the **share of the runners caught**: 0% is a perfect game for the runners, 100% for the chasers.

## What to look for

Nobody programmed any of these, and none is guaranteed to appear:

- **Chasers:** heading for the nearest runner, then for *where it's going*, then coming from two sides.
- **Runners:** fleeing straight, which ends in a corner; then turning away along the wall; then keeping
  a crate or pillar between them and the chaser.

The order matters more than the tricks. A trick appears when the other side makes it necessary.

## Reading the view

**Orange** players are chasers and **blue** ones are runners; the point shows where each is heading. A blue cross marks where a
runner was caught. The white ring is the selected player. From it, thin lines feel for walls and dashed lines lead to
everyone it can see. The two eye buttons next to full screen hide those lines, or the trails.

A round is one game in each training arena, all at the same time. Click an arena's name to watch it.
Under the arena it says when one side is played by an older copy.

## Testing, and playing yourself

Test mode uses arenas nobody trained in.

- **Who plays:** pick a saved round for each side, say the latest chasers against runners from early in training.
- **You play:** take one chaser or one runner yourself. The arrow keys point where to go; your player turns and runs that way,
  with the same speed and turning as everyone else on its side. After each game it waits for you to press Space.
- **Every version against every other:** the table that shows who really got better. The
  [Self-play chapter](../../core/learners/self_play.md) explains how to read it.

## Things to try

| Change | What happens |
|---|---|
| *Chasers' speed* up a little | One side runs away with the game. Does the other still learn anything? |
| *Crates and pillars* 0 | Nowhere to hide. Needs a reset. |
| *Sight* 5 | Everyone is nearly blind, and searching matters more than running. |
| *Shared credit* 0, then 1 | Lone hunters, or a team with passengers? |
| *Chasers* 1, *Runners* 1 | A duel. Needs a reset. |

## In the code

- [\_\_init\_\_.py](__init__.py): the scenario and its model.
- [world.py](world.py): the arena (`make_arena`), one tick of the game (`step`), what blocks movement (`_collide`),
  and what each player senses (`_observe`).
- `frontend/src/scenarios/tag/view.tsx`: the arena seen from above.
