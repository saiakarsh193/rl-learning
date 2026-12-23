---
title: Muscle walkers
summary: A 2D body of bones and muscles learns to walk. The networks only decide how hard each muscle pulls; standing, stepping and balance they have to find for themselves.
---

# Muscle walkers

**The project:** a body seen from the side, a human or a dog, standing at the start of a
30 m course. It has bones, joints, and muscles that pull on them. A small neural network
sets how hard each muscle pulls, and that's all it controls. Nobody tells it what a step
is. At first the body crumples within a second; walking is whatever pattern of pulling
turns out to carry it forward without falling.

This chapter is about the body: how it's built, what it feels, how it's scored, and how
to read what you see. The learning techniques have their own chapters:
[PPO](../../core/learners/ppo.md) and [Neuroevolution](../../core/learners/neuroevolution.md).

## Why this is harder than driving

- **A car that does nothing stands still. A body that does nothing falls over.** Standing
  already takes constant small corrections.
- **No control does one useful thing.** A car has a pedal for "go". Here a single step
  needs a dozen muscles at the right strength in the right order.
- **The good moves come late.** Leaning forward looks great for half a second (it covers
  ground!) and then it's a fall. The learner has to give up a quick gain for a slower,
  better one.

## The body

![Two bodies from the side. The human has six muscles per leg: hip flexor, glute, quads, hamstrings, calf and shin. The dog has four muscles on each of its four legs.](images/bodies.svg)

- **Bones** are rigid rods between two points. The weight sits in the points: most of it
  in the hips and chest, little in the feet.
- **Joints** are where bones meet: hip, knee and ankle for the human; hip and knee, or
  shoulder and elbow, for the dog. Each has a range it can't leave. A knee bends back, never forward.
- **Muscles** run across joints. When one pulls, it turns the joint and pushes the two
  bones opposite ways.

There are no arms, and the whole world is a flat picture: a walker can fall forwards or
backwards, but not sideways.

### How a muscle works

![Three panels. 1: a leg held straight by the quads and bent by the hamstrings. 2: a muscle's pull is greatest at its resting length and falls off when shortened or stretched. 3: a muscle pulls hardest while being stretched and weaker the faster it shortens.](images/muscles.svg)

A muscle can **only pull**, never push. So they come in pairs that work against each
other: quads straighten the knee, hamstrings bend it. Pull with both and the joint goes
stiff, which is useful for landing on, but tiring. Some muscles cross **two joints**: the
hamstrings bend the knee *and* swing the leg back, so one can't be done without a bit of the other.

How hard a muscle pulls is four things multiplied:

$$\text{pull} = \text{activation} \times \text{strength} \times \text{length factor} \times \text{speed factor}$$

- **Activation** (0 to 1) follows what the network asks for, with a short delay: about
  0.04 s to switch on and 0.06 s to let go. The network has to ask a little early.
- **Strength** is fixed per muscle. Quads are the strongest, the shin muscle the weakest.
- **Length factor:** strongest near the resting length. A deeply bent leg pushes off weakly.
- **Speed factor:** weaker the faster it shortens. While being *stretched* it's stronger
  than normal, which makes muscles good brakes.

This is a simplified version of the *Hill muscle model* used in biomechanics.

### The physics

Every tick (1/30 s) is cut into 16 small steps. In each one:

1. Muscles, gravity and joint limits push on the points, and the points move.
2. That stretches the bones slightly and sinks feet into the ground, so both are put
   right: each bone's ends are pulled back to its length, and points are pushed out of the ground.
3. A foot on the ground is held sideways by **friction**, up to a limit (*Grip*). Past it, the foot slips.

Moving first and correcting afterwards is called *position-based dynamics*. It's common in
games because it stays stable whatever the learner tries.

## What a walker feels and does

A body has no camera and doesn't know where it is. The human gets 22 numbers, the dog 28:

- **Joint angles** and **joint speeds**: where each joint is in its range, and how fast it's turning.
- **Balance:** how far the trunk leans and how fast that's changing, how high it is off
  the ground, and its speed forwards and upwards.
- **Feet:** whether each one is touching the ground.
- **Ground ahead:** its height 0.4, 0.8 and 1.4 m in front, to see a slope or bump coming.

It outputs one number per muscle, from $-1$ (relaxed) to $1$ (pull flat out).

None of the inputs says how far it has walked or which ground it's on. So whatever it
learns is about *the state of the body*, and has a chance of working somewhere new.

## Score

| Part | Points | Why |
|---|---|---|
| Distance | 1 per metre | the goal |
| Staying up | 0.5 per second | pays for balance before there's any walking to pay for |
| Effort | up to −0.5 per second | pulling with everything all the time is wasteful, and looks it |
| Finish bonus | 1 per second left on the clock | faster is better |

A walker is **out** when it **falls** (its trunk gets too low or tips too far), **stalls** (less
than 30 cm of new ground in 3 s), reaches the **finish**, or runs out of **time** (30 s).

*Staying up* must be worth less than the finish bonus. If a second on the course paid more
than a second saved, the best plan would be to dawdle. This is a general trap in
RL called **reward hacking**: a learner maximises what you score, not what you meant.

## The grounds

Three to train on, each run by every walker every round: **flat**, **hills** (long gentle slopes)
and **bumps** (short, low ones to trip over). Four more, two hilly and two bumpy, are only
ever used in **Test**. The first metre is always flat.

*Hilly grounds* and *Bumpy grounds* in the settings add more. A walker trained only on the
flat learns to expect the ground exactly where it was last step.

## The three models

### [PPO](../../core/learners/ppo.md?project=muscle-walkers.ppo): one network for 50 humans

Everyone shares one network and it learns from every step. Compared with the cars, it's set up differently:

- **A bigger network:** 32 hidden neurons, not 8. A dozen muscles have to be coordinated.
- **Quicker decisions:** a new one every 2 ticks (1/15 s). Balance can't wait longer.
- **More frequent updates:** after every 32 decisions. Early on a walker falls within a
  second, so waiting for long stretches of experience means learning from the same fall many times over.

→ [How PPO works](../../core/learners/ppo.md)

### [PPO dog](../../core/learners/ppo.md?project=muscle-walkers.ppo-dog): the same learner on four legs

Nothing changes but the body. Four legs make standing easy, so the hard part moves: not
*how do I stay up* but *in which order do I move my feet*. It's the easier body to get walking.

### [Neuroevolution](../../core/learners/neuroevolution.md?project=muscle-walkers.neuroevolution): 150 humans, bred

Each walker has its own network. The ones that score best have children.

This body suits evolution less than the cars do. It only sees each walker's **total** score, not which
moment went wrong, and almost every random change to a network that barely balances makes it
fall. Whether a run gets past lunging and falling depends a lot on luck, so try another *seed* if one gets stuck.

It also runs with *Staying up* at 0. With it on, the first network that manages to stand still
beats all the ones that fall while trying to walk, its children take over, and the whole population
ends up standing. That's a **local optimum**: every small change from there scores worse.
PPO gets out of it because it also learns from the *promising parts* of a failed try.

→ [How neuroevolution works](../../core/learners/neuroevolution.md)

## What you see

**The body.** The selected walker is drawn with its bones and muscles. A muscle is thin and
dark when relaxed, thick and bright red when it pulls hard. The far-side leg is dimmed.
The others are shadows behind it, or full bodies in a small test race. Click one to follow it.

**The course** runs along the bottom, with a dot for everyone.

**The gait chart** below shows the last 4 seconds of the selected walker. The top rows are its
feet: a bar while that foot is on the ground. Under them is one row per muscle, brighter when it pulled
harder. At the start of training it's noise. Once it walks, the same pattern repeats every
step, with the left leg's rows half a step behind the right's.

![Footfall patterns. Human: walking has always a foot down, running has gaps with none, hopping moves both feet together. Dog: in a walk feet land one after another, in a trot diagonal pairs land together, in a bound the hind pair then the front pair.](images/gaits.svg)

These are the textbook gaits. Compare them with what a network came up with: nothing asks it to walk
like a real animal, so expect limps, shuffles and hops. Any gait that covers ground
without falling is a good one as far as the score goes.

The two eye buttons next to full screen hide the muscles or the gait chart.

**The brain panel** shows the network: what the body feels on the left, one output per muscle on
the right.

## Things to try

| Change | What happens |
|---|---|
| *Body* | Swap human and dog. Needs a reset: a different body is a different network. |
| *Gravity* 0.17 | The Moon. Does it still walk, or bound? |
| *Muscle strength* 0.6 | Can it still hold itself up, and what does it do differently? |
| *Effort cost* 2 | Calmer walking, or a walker that decides moving isn't worth it. |
| *Grip* 0.3 | Ice: pushing off hard makes the foot slip. Try it on a policy trained with full grip. |
| *Hilly grounds* 0 and *Bumpy grounds* 0 | Trains on the flat only. Test it on the unseen grounds. |
| *Staying up* 3 with *Finish bonus* 0 | Reward hacking on purpose. |

## In the code

- [\_\_init\_\_.py](__init__.py): the scenario and its three models.
- [world.py](world.py): everything about the body. `_human` and `_dog` describe a body as plain data (points,
  bones, joints, muscles), so a new animal is a new function like them. `_simulate` is the physics, compiled with
  Numba; without Numba it still runs, but far too slowly to train. `make_ground` builds the grounds, and
  `step` does the scoring.
- `frontend/src/scenarios/muscle_walkers/view.tsx`: the body, the course and the gait chart.
