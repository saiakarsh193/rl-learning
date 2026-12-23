---
title: Self-driving cars
summary: Cars with sixteen distance sensors learn to drive, two ways: by evolution and by reinforcement learning. Then they race circuits they've never seen, each other, and you.
---

# Self-driving cars

**The project:** fifty cars on a race track, each with sixteen distance sensors and a tiny
neural network. At first they're random: most spin or drive straight into a wall. Two
models learn to drive from there, in completely different ways, and then face racing
circuits they have **never seen**. In the **sandbox** you can race any of them, from any
point in their training, against each other and against yourself.

This chapter is about the cars: what they see, how they move, how they're scored, and
what the two models do with that. Each model's technique has its own chapter:
[Neuroevolution](../../core/learners/neuroevolution.md) and [PPO](../../core/learners/ppo.md).

## What a car sees and does

A car has no map and doesn't know where it is. Each tick it gets 21 numbers, in three groups:

- **Sixteen distance sensors**, named by their angle from straight ahead, to the
  left or right of the nose: one dead **ahead**, then **5°**, **20°**, **30°**, **45°**, **60°** and **90°** on
  each side fan out from the front; **135°** on each side look back over the
  shoulders, and one looks straight **behind**. The front ones are packed closest, where
  corners are judged; the pair at 5° tells, by which one is shorter, which way the road
  bends. The one dead ahead catches an obstacle that would fit between those two. The ones looking back matter little when racing
  forwards, but tell a car that has spun or is sliding which way the road went.
  (Settings → *Distance sensors* also offers 3, 5, 7, 11, 15 and 17.) Each reports how far the
  nearest wall or obstacle is along its ray, scaled to 0…1, where 1 means nothing within range. The
  range is 60 m, six track widths: enough to see a hairpin coming while there's still
  room to brake. Click a car to see its rays: red dots mean a wall is close.
- Its own **speed**, and how much it is **sliding** sideways (−1…1; a driver feels this
  through the seat).
- Where its own controls are right now: the **steering** wheel, **throttle** and
  **brake**. They lag behind what it asks for (below), so these tell it whether it's
  already turning or already braking.

Each tick (1/30 s) it outputs three numbers in $[-1, 1]$, each one a **target**: where
it wants that control to be.

- **steer:** $+1$ full left, $-1$ full right, $0$ straight
- **throttle** and **brake**, two separate pedals: above $0$ presses that pedal that
  much, $0$ or below leaves it off. So it can brake without lifting, lift without
  braking, coast with neither, or (badly) press both, and then the brakes fight the engine.

Like hands and feet, the controls have a top speed (**rate limits**), so they move
*towards* the target rather than jumping there: the wheel goes from centre to full lock
in 1/3 s (lock to lock in 2/3 s), the throttle from off to flat out in 1/6 s, the brakes
slightly faster. Nothing can jump from one extreme to the other between ticks.

This is how real driving splits the work. The driver (or a self-driving car's planner)
decides *where* the wheel should be; arms, or the steering motor, get it there as fast
as they physically can.

The brain panel's **Controls** section shows both at once. The bars are where the wheel
and pedals **are**; a white mark on each is where the network **wants** it. On a steady
straight the two sit together. When it suddenly asks for full lock or a hard brake, the
mark jumps and the bar chases it: that gap is the rate limit at work. It also explains
why a car must act a little early. Full brake is 1/8 s away and full lock 1/3 s, so a
policy that reacts only at the last moment is already too late, and learning has to
start the brake or the turn before it's strictly needed, just as a real driver does.

Why not outputs that say how fast to *move* each control (deltas)? They'd be realistic
too, at the level of the hardware, but much harder to learn. With deltas the right
output depends on where the control already is, so holding a steady bend means turning
in, holding, then unwinding, all with timing. And a hard brake held for a second, the
thing a hairpin needs, takes many decisions in a row pushing the same way, which random
exploration almost never stumbles on. With targets it's one output above zero.

Your own car in the sandbox works the same way: the keys say where you want the wheel
and pedals, and the car moves them there as fast as they go.

### The physics

Simple, but with the things that make racing hard:

- **Tyres have a grip limit.** They can push the car with at most a certain acceleration,
  and braking, accelerating and turning all share it (the *friction circle*). Braking
  hard while turning leaves less grip for the turn.
- **Downforce:** grip grows with speed², like an F1 car's wings pressing it down. A
  fast car can corner harder than a slow one, but not hard enough for a hairpin.
- **Engine:** strong pull when slow (limited by traction), fading as speed rises
  (limited by power). **Drag** grows with speed², which sets the top speed.
- **Steering** turns the front wheels; at speed $u$ that asks for a turn rate of
  $u \tan(\text{angle}) / \text{wheelbase}$.
  The steering is **speed-sensitive**, like a real car's: the most the wheels can turn
  shrinks as speed rises, to half at 22 m/s and about a third at top speed. A fast car
  can't use full lock anyway (it asks for far more turn than the tyres can hold), so this
  costs it nothing, and a twitch of the wheel at speed becomes a small one.
- **Sliding:** if a turn asks for more grip than is left, the tyres can't hold the car
  on its line. It keeps some sideways speed, slides wide and scrubs off speed. You'll see
  **tyre smoke**, and the car's nose points into the corner while it drifts outward.

![The physics in three pictures. 1: the car from above, front wheels steered; its velocity (gold) splits into forward speed u along the nose and a sideways slide w. 2: the friction circle; braking with 60% of the grip leaves 80% for turning. 3: grip, engine pull and drag against speed; top speed is where engine meets drag.](images/car-physics.svg)

So arriving too fast means sliding into the wall. A good driver brakes in a straight
line before the corner (watch for the red **brake light**), turns in, and accelerates out.

A car is out when it **crashes** (leaves the track), **hits an obstacle**, **stalls** (no new ground in 3 s),
goes the **wrong way**, **finishes** its laps, or hits the **time limit**.

## Two kinds of track

Every track is generated from a number, its **seed**: the same style, seed and shape
settings always build the same track. In the sandbox you can type any seed to build that track. None of them copies a
real circuit; they're drawn the way real ones are, so they feel similar.

![Three generated loops. A ring bent by overlapping waves; the dashed line is start/finish.](images/loops.svg)

![Three generated circuits. Long straights ending in hairpins, chicanes, and corners pulled in so the track doubles back.](images/circuits.svg)

| | Loop | Circuit |
|---|---|---|
| shape | a ring bent by a few overlapping waves | an F1-style polygon of 9–14 corners, some pulled far in |
| bends | flowing; 5–10 tight ones, the tightest about 1 track width in radius | sharp corners at the ends of straights; hairpins down to about 0.7 widths |
| straights | short: it's almost always turning | long, some with a chicane |
| asks a driver for | steady steering at a fairly constant speed | flat out, then **hard braking** for a hairpin, then back on the power |

- **Loops** are flowing rings with no straights or chicanes. Their bends still get
  tight, down to about one track width in radius, so a car has to lift for some of them.
- **Circuits** are built the way real racing circuits are drawn, with long straights,
  **hairpins**, fast **sweepers** and **chicanes** (step by step below). Kerbs mark the
  tight corners.

Hairpins are where circuits get hard. Their tightest corners are about 0.7 track widths
in radius, tighter than any loop, and they come at the end of long straights. At full
speed the tyres can only manage a wide arc, so a car has to *brake hard* before a hairpin.
A loop asks for a lift here and there, never that.

### How a track is built

The generator is in `make_circuit` and `make_loop` in
[world.py](world.py). The seed drives every random choice,
so the same seed and settings always give the same track. The sandbox lets you change the
settings below; the defaults build the tracks the models train and test on.

**A circuit** is drawn the way you'd sketch a race track by hand, in four steps:

![How a circuit is built, step by step. 1: eleven corner points scattered round a circle. 2: three of them pulled in towards the middle, so the track will double back there. 3: each corner rounded off, sharp ones into tight bends, gentle ones into sweepers. 4: the finished track, with a chicane added on one long straight.](images/circuit-builder.svg)

1. **Corners.** Scatter points round a circle (squashed a little, so it isn't round).
   The track will join them up, so each point becomes a corner. *Corners* sets how
   many; **0 means "let the seed choose"**, somewhere from 9 to 14.
2. **Hairpins.** Pull some points in towards the middle. The track has to go in and
   come back out, so it doubles back on itself there: a **hairpin**. *Hairpins* is the
   share of points pulled in (0.35, about a third, by default).
3. **Round the corners.** Join the points with straight lines and round off each corner
   with an arc. A corner that turns more than about 115° gets a tight radius, under a
   track width; the rest get a wider one, up to 4 widths. Where two corners are close,
   both arcs shrink to fit the straight between them.
4. **Chicanes.** A straight longer than 70 m may get a **chicane**: the road swings to
   one side and back over about 40–50 m. *Chicanes* is the chance each long straight
   gets one (0.55 by default). Finally the start/finish line goes in the middle of the
   longest straight, and the whole track is turned to a random angle.

The result is checked: the walls mustn't fold over in a tight corner or touch where two
parts of the track pass close by. The presets must also be 500–800 m long with at least
one hairpin. If a try fails, the generator draws again from the same seed's random
numbers, until one passes. *Size* scales the outline: straights get longer, but corner radii are set in track widths, so corners stay as tight (and the road stays 10 m wide).

**Corners and chicanes are different things.** Corners are the outline's turning
points, where the track changes direction. A chicane is extra: a wiggle *on* a
straight, after which the track carries on the way it was going. Real circuits add
them to stop cars reaching full speed on a long straight.

The parts of a circuit, in racing words:

![A circuit with its parts labelled: the long straight with the start/finish line, a hairpin, a sweeper and a chicane.](images/circuit-parts.svg)

| Word | What it is | What it asks of a driver |
|---|---|---|
| **straight** | a long run with no turning | flat out |
| **hairpin** | a U-turn, where the track doubles back | brake hard before it, turn in slowly, power out |
| **sweeper** | a long, gentle bend | stay fast, steer smoothly |
| **chicane** | a quick left-right wiggle on a straight | lift or brake a little, two quick steering moves |

**A loop** starts as a circle with waves added round its edge, like a wobbly ring:

![How a loop is built: a circle; then waves added round its edge (the default settings); more turns, 14 waves, giving more bends; more curviness, deeper waves giving tighter bends.](images/loop-builder.svg)

- *Turns*: how many waves (8 by default). More waves, more bends round the lap.
- *Curviness*: how deep the waves are (1 by default). Deeper waves, tighter bends.
- *Size*: scales the ring.

The preset loops must have at least one bend about a track width tight, so a car has to
slow for it. A custom track built in the sandbox skips the preset rules (length,
hairpin, tight bend), so any settings can work as long as the walls fit.

**Which way round.** Both builders go round the circle anticlockwise, so every track
turns left one full turn (360°) more than it turns right: roughly two left-handers for
every right-hander. A driver that only ever sees such tracks gets good at left turns and
can be caught out by a sharp right. *Clockwise* fixes that: it mirrors the finished track
left to right, so it runs the other way round and every left-hander becomes a right-hander.
Same corners, same length, opposite direction.

## The training plan: three stages

Both models follow a small **curriculum**: easy tracks first, harder ones once the basics
are there. Three stages, always in this order, 70 rounds in all by default:

| Stage | Rounds | Trains on | Laps |
|---|---|---|---|
| 1 · loops | 0–9 | 3 loops, 1 of them clockwise | 2 |
| 2 · circuits | 10–39 | 5 circuits, 2 of them clockwise | 2 |
| 3 · big circuits | 40–69 | 5 bigger circuits (size 1.6, 16 corners, hairpins 0.5), 2 of them clockwise | 1 |

Each stage's *Clockwise* setting says how many of its tracks run clockwise (every second
track first, so the directions alternate). That way the cars meet right-handers as often as
left-handers. Stage 3 also has more hairpins than the normal circuits (*Hairpins* 0.5 instead
of 0.35), so near-U-turns, sharper than anything on the normal circuits, are part of training
too rather than a surprise later.

Testing uses a separate set of circuits that no stage trains on, so it shows how well a
car drives tracks it has never seen: some normal-size circuits like stage 2's, and some with
stage 3's bigger shape (its *Size*, *Corners* and *Hairpins*), so a test covers both. A stage drives the same tracks in every one of its
rounds; which ones, down to every setting, is saved with the run (below).

![Five generated circuits, the kind the circuit stages train on: long straights and hairpins that demand hard braking.](images/curriculum-circuits.svg)

- **Stage 1, loops.** A random car can't get round a hairpin at all, so with circuits
  from the start every car fails the same way and the scores barely tell them apart:
  there's little for selection or gradients to work with. Loops give a smooth slope to
  climb first: steering, staying on the road, a lift for a tight bend.
- **Stage 2, circuits.** The circuits ask for the one thing loops never do: braking
  hard at the end of a straight. The loops are left out, so all the training time, and
  all the reward, goes to that skill. Kept alongside, easy tracks would make up much of
  each round's score, and a learner can do well just by polishing what it already knows
  instead of learning to brake. The risk of leaving them out is **forgetting** the easy
  tracks, which a Test on a loop shows.
- **Stage 3, big circuits.** Longer tracks with more corners, so corners come in more
  combinations (a left bend straight into a right hairpin, say) and no handful of tracks
  can simply be memorised. They're long, so one lap each by default.

A new kind of track needs **fresh exploration**: by the end of a stage a learner has
grown confident, and confidence means trying less. How each model gets bolder again
when the tracks change is in its own chapter.

What to expect on the progress chart at each stage change: the scores drop as cars meet
tracks they can't drive yet, then climb again. The round header lists the round's tracks
in order, with ✓ for ones already driven, so you can see which stage it's in; each
round's record also notes its stage.

Training runs the full plan: the "solved" and "patience" stop conditions are off, since
solving the loops early or a slow patch after a stage change shouldn't end it.

![Training, generation 0: the round's tracks under the heading (the one being driven highlighted), all the cars on the grid, the timing tower, and car #1's network on the right.](images/training-view.jpg)

### Obstacles

**Barrels and boxes** can stand on the road. They're off by default: switch on *Obstacles in
training*, *Obstacles in tests* or both in a run's settings. Then there are 4 per kilometre
in stage 2, 6 in stage 3 and 4 in tests. A car that touches one is out, just as with a wall.

- **They're spawned, not part of the track.** Every round puts them in new random spots.
  Fixed ones would be memorised along with the corners; moving ones can only be dealt with
  by looking. Within a round every car faces the same ones, so scores stay comparable.
- **No new input.** A sensor reports the distance to the first thing in its way and doesn't
  say what it is. So a car isn't told "obstacle": it sees a short reading with open road
  beside it, and has to learn that the way past is on the open side. That's also why the
  skill can carry over to other things on the road, like another car in the sandbox.
- **There's always a way past.** Each one stands towards one side, with room to pass on the
  other. None stand near the start line, in the tightest bends, or close behind another.
- **None in stage 1:** steering comes first. A car that can't hold a lane yet learns
  nothing from being knocked out by a barrel.
- **In tests** they stand in random spots that stay the same for each test
  track, so every policy is tested on the same ones.

What to expect: scores move around more from round to round, because some rounds put the
obstacles in harder places than others. Look at the trend, not at single rounds.

The numbers per kilometre are settings too, one per stage and one for tests. Changes apply
from the next round. When comparing two runs' test results, check that both were tested with
obstacles or both without.

What they don't teach: obstacles stand still. Judging a car that is itself moving,
braking or coming from behind is a different skill, which would need cars that train
against each other. In training, cars still drive through one another.

**Settings** (the world tab) has a block per stage: its *Rounds* (0 skips the stage),
*Tracks* (how many different tracks it trains on), *Laps* and *Obstacles*, and for stage 3
its circuits' *Size* and *Corners*. Rounds, laps and obstacles apply at once; tracks, size and corners
wait for a reset. The round limit (70) is under the stop conditions in the Run tab: keep
it at the total of the stages, or past the end the last stage simply carries on.

**What gets saved.** The plan is written to the run's `project.json` as one block:
every stage with the rounds it covers, its laps, its obstacles per km, and each of its
tracks in full (style, seed, every shape setting, width and length), plus the unseen test
tracks. A track is rebuilt exactly from its style, seed and settings, and a round's
obstacles from the track and the round's number, so any run can be replayed later.

## Score: distance, quality, then speed

A car's reward each tick is the distance it covered, in laps, **times its driving
quality** (below). Finishing a track adds a **time bonus**: 1 for an instant finish,
falling to 0 at the time limit. The limit is set per kilometre of driving (laps × track
length; 120 s per km by default), so a longer track or more laps get more time and the
bonus means the same on every track. So its score on a track is laps driven (scaled by
quality) plus that bonus. A round drives every training track once, all of them at the same time with one copy of
each car on every track (you watch one; click a track's name above the view to switch), and the score is
the total. That gives a clear order: get further, then drive cleaner, then finish faster.

### Driving quality

Quality starts at 1 each tick and drops for two kinds of sloppy driving:

- **Too fast for the bend.** Every point of the track has a **safe speed**: the fastest
  the tyres could hold that bend on the centre line (where
  $v^2 \times \text{sharpness} = \text{grip} + \text{downforce}$, with sharpness =
  1 / radius, averaged over about 10 m of road), times a margin of 0.85. A straight's
  safe speed is far above top speed; a hairpin's is a crawl. Going 20% over it loses
  0.2 quality (with the default weight of 1).
- **Steering moving.** A car can **wobble**: drift a little left, steer hard right,
  overshoot, steer hard left, and so on. Moving the wheel at its top speed loses 0.3
  quality (default weight), slower moves less. A smooth driver moves the wheel into a
  bend and back out and loses a little; a weaving one loses a lot, all the time. It's
  measured on the wheel as it really moved, after the rate limit.

Quality never drops below 0.5, and it **multiplies** the ground covered:

$$\text{reward} = \text{distance this tick} \times \text{quality}, \qquad 0.5 \le \text{quality} \le 1$$

Why multiply, not subtract? A penalty taken off the score costs points even when the car
barely moves. At the start of training a random car earns almost no distance but still
steers about, so subtracted penalties would outweigh everything, and the cheapest way to
avoid them would be to stop driving: crash or stall early. **A penalty that's cheaper to
dodge than to satisfy teaches dodging.** As a multiplier, quality can only shrink what a
car earns by moving, never make it negative, so driving forward always beats stopping.
It also scales itself: early on, when cars barely move, it barely matters; once they
drive well, it shapes *how* they drive.

Under the progress chart, the **Score breakdown** shows what the average car's score is
made of, round by round: *distance*, *finish bonus*, and what quality cost, *lost:
corner speed* and *lost: steering*. The four add up to the average score. Watch the
two losses shrink towards 0 as the cars learn to respect corners and steady their
hands. Settings, under the world: *Quality: corner
speed*, *Safe corner speed*, *Quality: steering* (0 = ignore each) and *Lowest quality*.

PPO cars in training still weave a little: their random spread nudges the steering
every few decisions, which is exploration, not the policy. Test mode drives with the
mean action, with no spread, and shows how smooth the policy really is.

The **timing tower** (top left of the track) is the running order, like on TV: cars that
finished, by time, then cars still racing by distance (with their gap to the leader),
then cars that are **OUT**. Each track keeps its **record**, the fastest finish so far.

## Two models, one task

Both models use the same car, the same 21 inputs and 3 outputs, and the same shape of
brain: a network with one hidden layer of 8 neurons,

$$h = \tanh(W_1 x + b_1) \qquad \text{action} = \tanh(W_2 h + b_2)$$

Click any car to see its network live. *Signal now* shows what flows through each
connection at this instant: watch a sensor go short as a wall approaches and the steering
swing. What differs is how the weights get found.

### [Neuroevolution](../../core/learners/neuroevolution.md?project=self-driving-cars.neuroevolution): 50 networks, bred

Every car has **its own** network. Nothing changes while they drive. When every car is
out on the last track, the best three are kept, the top fifth (10 cars) have children (mixed and
mutated copies), and the children make up the next generation. Good weights spread
because their owners get further. **Yellow** cars are elites from the last generation.

What it uses: a **population**, **fitness** = the round's total score, **selection**,
**crossover**, **mutation**. It never learns from a single moment: a car that crashed
at the second corner and one that crashed at the tenth only differ in their totals.
→ [How neuroevolution works](../../core/learners/neuroevolution.md)

### [PPO](../../core/learners/ppo.md?project=self-driving-cars.ppo): one network, reinforcement learning

All 50 cars drive with **the same** network, each adding its own random spread to the
actions (that's its exploration). Every 128 decisions (each held for 4 ticks), the
network is updated from all their steps at once: actions that went better than its
**critic** expected become more likely, worse ones less, in small, clipped steps.

What it uses: a **policy** that outputs a distribution, a **value** estimate (the critic),
**advantages**, the **discount** $\gamma$, **reward shaping** (a crash penalty only it
sees), and gradient descent with **backpropagation**. It learns *while* they drive,
from every decision, so it knows which moment of a run went wrong.
→ [How PPO works](../../core/learners/ppo.md)

### How they compare

| | Neuroevolution | PPO |
|---|---|---|
| networks | 50, one per car | 1, shared |
| learns | between generations, from totals | every 128 decisions, from each step |
| explores by | mutating weights | random spread around each action |
| average vs best | average stays about half of best | average closes in on best |

The last row is the clearest difference on the progress chart. In neuroevolution, most of
each generation are fresh mutants, and most mutants of a fast driver crash, so the
average stays well below the best. In PPO every car *is* the best network plus a little
noise; as the noise shrinks, nearly every car drives like the best, and the average
closes in on it.

A round means the same in both: every car drives every training track once. So they get
the same amount of driving per round, and rounds compare fairly.

## Did it learn to drive, or learn the tracks?

Both models are tested on 5 **circuits** they have never trained on. Switch a model to
**Test** and evaluate: each track gets a thumbnail with its path on it.

What decides whether a skill carries over is whether the training **asked** for it.
Loops teach steering and lifting for a tight bend, but nothing on a loop asks for hard
braking at the end of a long straight. A car that only ever drove loops will tend to
arrive at its first hairpin far too fast and slide into the wall. Sometimes evolution
or chance produces a careful enough driver anyway, but nothing pushes it there, so it
comes and goes. That's not a bug in the learner. **A learner can only be as good as the
situations it trained on**, and when the training doesn't demand a skill, whether it
shows up is down to luck. That's what the circuit stages of the training plan are for.

That's why stages 2 and 3 exist, and why they end on bigger circuits with more corners:
the more kinds of corner and combinations of corners it trains on, the less is left to
luck on a track it has never seen.

Watch what happens as it keeps getting faster on its training tracks: its unseen
results can **wobble** from one evaluation to the next. Going faster means less safety
margin, and a margin that was just enough on the known corners may not be on new ones.
Speed versus robustness is a real trade-off, and it's the same fragility that keeps the
average below best on the progress chart.

Why can it carry over at all? Compare the [maze](../maze/chapter.md). A maze explorer saw "cell 14",
which means nothing in another maze. A car sees "wall close on the left, road open
ahead", which means the same thing on every track. **Good inputs make generalization
possible; varied training makes it happen.**

## The sandbox

The **Sandbox** (last in the list on the left) races saved models against each other:

- **Track:** a **preset** from the dropdown (the training and unseen tracks), or a
  **custom** one. A custom track is a style (loop or circuit), a seed, and that style's
  shape settings, which are the generator's own knobs:

  | Style | Setting | What it does | Default |
  |---|---|---|---|
  | both | *Size* | scales the outline: longer straights; corners stay as tight (their radius is set in track widths) | 1 |
  | loop | *Turns* | how many waves shape the ring: more waves, more bends | 8 |
  | loop | *Curviness* | how deep the waves are: deeper, tighter bends | 1 |
  | circuit | *Corners* | how many corners (0 = a random 9 to 14) | 0 |
  | circuit | *Hairpins* | the share of corners pulled in deep, which become hairpins | 0.35 |
  | circuit | *Chicanes* | the chance a long straight gets a chicane, a quick left-right wiggle added on top of the corners | 0.55 |
  | both | *Width* | metres between the walls. Corners are sized in track widths, so a narrower track also has tighter corners, and the same seed gives a somewhat different track | 10 |
  | both | *Clockwise* | mirrors the track so it runs clockwise: every left-hander becomes a right-hander | off |

  The same style, seed and settings always build the same track, and its name says
  how it was made: "circuit 42 · size 1.5, corners 18, clockwise". With default settings, seeds
  1, 2, 3… are the presets. The presets also follow two rules a custom track drops: a
  loop must have at least one bend about a track width tight, and a circuit must be
  500–800 m with at least one hairpin. So any settings can work, as long as the walls
  don't fold or touch. *Width* works just like a run's own *Track width* setting, so a
  sandbox track at 7 m is the one a run with 7 m tracks would train on.
  The sandbox opens on a big, twisty circuit (*seed* 7673, *Size* 2, *Corners* 16) with a
  166° right-hand hairpin, sharper than any corner on the default training tracks: a good
  test of whether a model learned to drive or learned its tracks.
- **Race options:**
  - *Laps*: how many laps every car drives, 2 unless you change it. The time limit grows
    with the laps.
  - *Obstacles*: off, or on with so many per km. *Shuffle* moves them; otherwise they stay
    put, so a race can be repeated.
  - *Cars collide*: cars are solid. Two that touch push each other apart and trade speed, so
    a bump can send one into the wall. Off, they pass through each other.
  - *Sensors see other cars*: a car's rays stop at the other cars too. With this on and
    collisions off you can watch how a policy reacts to traffic without paying for its
    mistakes; the other way round, cars hit each other blind.

  With either of the last two on, the cars start on a **staggered grid** in lineup order,
  since they can't all stand on one spot. A car that's out or has finished is a ghost: it
  stays on screen, but nothing hits or sees it.
- **Lineup:** add cars from either model: its *latest* policy or any saved
  snapshot (Neuroevolution saves every 10 generations, PPO every 5 rounds). The same one
  twice is fine.
- **Drive one yourself:** a white car you drive with the arrow keys or WASD. Space starts
  and pauses. A small floating **driver's view** opens with it: your car stays still in
  the middle, pointing up, and the track turns and slides past it, zooming out as you
  speed up. That's much easier than following a tiny car round the map. While it's open
  the arrow keys always drive; closing it takes your car out of the race. You see the
  track; they see 21 numbers.

Click any car to see its network, whichever model it belongs to. Nothing learns in the
sandbox, and it saves nothing: it only reads the models' data.

Things worth racing: generation 1 against the latest (what training bought), Neuroevolution
against PPO on a circuit neither has seen, and yourself against the best of them. A
narrower *Width* shows how each model copes with less room and tighter corners. With
collisions and *Sensors see other cars* on, a policy trained with obstacles against one
trained without shows whether avoiding barrels helps with cars.

## Things to try

These change the world, in either model's *Settings*:

| Change | What happens |
|---|---|
| Stage 1 *Rounds* 0 | Circuits from the start: watch how long the first finish takes. |
| Stage 2 *Tracks* 1 vs 8 | One circuit is quick to learn but easy to memorise; more circuits are slower but carry over better to unseen ones. |
| Stage 3 *Size* 2, *Corners* 20 | Even longer, busier circuits for the last stage. |
| Every stage's *Clockwise* 0 | Only anticlockwise tracks, the left-heavy diet: try the result on a clockwise track in the sandbox. |
| `sensors` 11, 5 or 3 | Less to see. Can it still take tight corners? |
| *Obstacles in training* on | A bumpier learning curve. Race the result against a run trained without them, with obstacles on in the sandbox. |
| `width` 7 | Narrower tracks punish wobbly drivers. |
| `laps` 1 vs 3 | More laps: a mistake late in the race costs more, so steadiness matters more. |

The model chapters list the knobs of each learner.

## How it got here

The cars weren't built this way in one go. Each change below altered what a car sees, how
it moves, what it's scored on, what it trains on, or how fast training runs, roughly in
the order they were made. Interface and doc changes are left out. It's worth knowing when
reading older notes or comparing with an older saved run: a policy only makes sense on the
version of the world it was trained in.

1. **Neuroevolution** cars on generated loops and circuits, with distance sensors.
2. **F1-style circuits:** hairpins, chicanes and long straights, harder than the loops.
3. **Physics:** tyre grip, downforce, braking and sliding instead of simple arcade turning.
4. **Finish time** counts: a faster finish scores a bigger bonus.
5. **More inputs:** the car feels its own steering and throttle; brake became a separate output.
6. **PPO** added as a second model, real reinforcement learning, on the same tracks.
7. **First curriculum:** loops first, then circuits.
8. **Outputs** tried as changes per tick (deltas), then back to targets that the controls
   chase at a limited rate (see *What a car sees and does*).
9. **Sensors** doubled, then a rear one added.
10. **Corner and steering penalties** tried, then dropped: cars learned that stopping early
    was the cheapest way to avoid them.
11. **Driving quality** multiplies the distance a car earns, so sloppy driving costs points
    without ever making stopping worthwhile.
12. **Speed-sensitive steering:** less lock at speed, so a twitch at speed stays small.
13. **Three-stage plan** (loops, circuits, big circuits), with rounds, tracks and laps set per stage.
14. **15 sensors**, spread over the front, sides and rear.
15. **All of a round's tracks driven at once**, and only the walls a ray can reach tested.
    Same results, faster rounds.
16. **The best policy checked every 5 rounds** instead of after nearly every round.
17. **Sensors compiled with Numba**: exact readings, much faster
    (see [Optimisations](../../core/chapter.md#optimisations)).
18. **Bigger test circuits:** 3 of the 5 unseen circuits use stage 3's shape.
19. **Clockwise tracks** in every stage and **sharper hairpins** in stage 3, so right-handers
    and near-U-turns are part of training (see *Which way round* under *How a track is built*).

20. **Obstacles** (optional) in new random spots every round, and a **sensor dead ahead** (16 in all) to
    see them with. In the sandbox, cars can collide and see each other.

## In the code

- `rllab/scenarios/self_driving_cars/__init__.py`: the scenario and its two models
  (`SCENARIO`), each with its own run data in `data/self-driving-cars/<model>/`.
- `rllab/scenarios/self_driving_cars/world.py`: the two track generators (`make_loop`, a
  ring wobbled by sine waves; `make_circuit`, a polygon with rounded corners and
  chicanes), the ray casting that finds wall distances for every car at once, and `step`:
  the physics (grip, downforce, sliding) for all cars at once, plus lap timing.
  `place_obstacles` spawns the obstacles; `_bump` is the cars' collisions.
- `rllab/core/learners/evolution.py` and `rllab/core/learners/ppo.py`: the two models.
- `rllab/core/sandbox.py`: the sandbox. It loads saved policies from any model's data
  folder and drives one car each; a person's car takes its actions from the keyboard.
- `frontend/src/scenarios/self_driving_cars/view.tsx`: the track with every car, the
  timing tower and lap times. `frontend/src/core/Sandbox.tsx`: the sandbox page.
