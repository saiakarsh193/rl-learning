---
title: Self-play
summary: Two sides learn by playing each other. The opponent is the lesson, and it keeps getting harder. Two PPO networks, a pool of old copies, and why a flat score can mean everyone is improving.
kind: model
learner: self_play
order: 4
---

# Self-play: the opponent is the teacher

The other techniques learn in a world that holds still. A track is as hard on the last
day of training as on the first. In a game between two sides, most of what makes the
world hard is *the other side*, and it's learning too.

That gives you something for free: an opponent that is always about as good as you are.
At the start both sides are clumsy, so clumsy tricks work. Once they stop working,
the next trick has to be better. Nobody has to design a list of lessons from easy to
hard, because each side is the other's lesson.

## Two PPOs in one game

Each side has its own network, shared by all of its players, and each network is trained by
[PPO](ppo.md), exactly as described there. What's new is only what goes in:

- side one learns from what **its** players saw, did and earned;
- side two learns from what **its** players saw, did and earned;
- they're the same games.

Neither side is told what the other will do. To a chaser, the runners are just moving
parts of the world, like a wall that dodges.

## Two ways it goes wrong

**Going in circles.** Think of rock, paper, scissors. Rock learns to lose to paper, so
it becomes scissors; paper then becomes rock; scissors becomes paper, and everyone is back
where they started. Each step beat the opponent of the moment, and nobody got better.
In a real game it looks like this: runners stop using an old trick, so chasers forget how
to counter it, so the old trick works again.

**One side runs away with it.** If one side wins every time, *neither* learns much. The
loser gets the same bad result whatever it tries, so nothing stands out as better. The
winner gets the same good result whatever it does. Learning needs games that could go
either way, so the rules have to be roughly fair.

## Remembering the past

The cure for circles is to keep playing old opponents. Every few rounds a **copy** of both networks
is put in a pool. In a share of each round's games, one side is played by a
copy picked at random:

![Six games of one round. In four, today's chasers play today's runners and both learn. In one, a copy of the chasers from an earlier round plays today's runners, and only the runners learn. In one, it's the other way round.](images/self-play-games.svg)

- **The copy doesn't learn.** It acts as it did then, random spread and all.
- **The side facing it does learn.** So beating today's opponent isn't enough: whatever it changes has to keep
  working against the older ones.
- **The sides take turns** at facing the past.

When the pool is full it's thinned out evenly, so it always reaches back to the first
round instead of only holding the most recent copies.

## Reading the score

In the other projects a rising line means it's getting better. Here it doesn't. Say
chasers catch half the runners, both sides then get much better, and chasers *still*
catch half of them. The line is flat and everyone improved.

So opponents have to be held still to see anything. The progress chart has three lines:

| Line | A side that improves... |
|---|---|
| **today vs today** | ...may not move it at all. It says who has the upper hand now. |
| **today's first side vs older second side** | ...sits above "today vs today" when the *second* side has improved since: its old copies are easier. |
| **older first side vs today's second side** | ...sits below "today vs today" when the *first* side has improved since: its old copies do worse. |

The full picture is **every version against every other**, in Test mode. Here's a made-up example, as
the share the chasers catch:

| | runners, round 1 | runners, round 50 | runners, round 100 |
|---|---|---|---|
| **chasers, round 1** | 10% | 5% | 0% |
| **chasers, round 50** | 80% | 50% | 30% |
| **chasers, round 100** | 95% | 75% | 50% |

- **The diagonal** (10, 50, 50) is what training shows you: from round 50 to 100, nothing seems to happen.
- **Down a column** the runners stay the same: 5, 50, 75. The chasers clearly kept improving.
- **Along a row** the chasers stay the same: 80, 50, 30. So did the runners.

If a number dropped going *down* a column, the newer chasers forgot something the older ones knew. That's the
circle problem, and the reason for the pool.

## Used in

- [Tag](../../scenarios/tag/chapter.md): chasers against runners in an arena with places to hide.

## What the brain panel shows

It's PPO's panel, for the side of the player you clicked. Above it is the list of this round's games and who plays
in each. When an old copy is playing the selected player, the panel shows the copy's network, and leaves out the
critic and the learning section, because copies don't learn.

## Things to try

| Change | What happens |
|---|---|
| *Games against the past* 0 | Pure today against today. Look for numbers that drop down a column in the version table. |
| *Games against the past* 1 | Always the past, never today. Both sides prepare for opponents that no longer exist. |
| *Keep a copy every* 50 | A sparser pool, with fewer old habits to stay ready for. |

## In the code

- [self_play.py](self_play.py): two `PPO` objects, the pool, and who plays whom (`_draw_matches`). `act` hands
  each side's rows to its own network, or to a copy; `observe` hands back only what each side may learn from.
- [project.py](../project.py): `play_versions` plays every version against every other.
- `frontend/src/core/learners/selfplay.tsx`: the panel. `frontend/src/core/GameTest.tsx`: Test mode for games.
