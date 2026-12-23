---
title: PPO
summary: Reinforcement learning with gradients. One network, an actor and a critic; actions that turn out better than expected get more likely, in small, clipped steps.
kind: model
learner: ppo
order: 3
---

# PPO: Proximal Policy Optimization

PPO is the workhorse of modern reinforcement learning: it trained OpenAI's Dota bots, it
is the default in most RL libraries, and it fine-tunes language models from human
feedback. It learns from **every step**, like [Q-learning](q_learning.md), but with a
neural network instead of a table, so it can handle continuous inputs and outputs and
generalize to situations it hasn't seen.

If you haven't, read [Q-learning](q_learning.md) first for the basics: states,
actions, rewards, the return and its discount $\gamma$, and bootstrapping.

## Two networks: an actor and a critic

**The actor** is the policy. It doesn't output an action; it outputs a **distribution**
to sample one from. For each control it gives a **mean** $\mu$, and the model keeps a
learned **spread** $\sigma$ (one number per control):

$$a = \mu(s) + \sigma \cdot \text{noise}, \qquad \text{noise} \sim \mathcal{N}(0, 1)$$

That randomness *is* its exploration: two cars in the same spot try slightly different
things, and learning finds out which worked better. As it grows sure of itself, learning
shrinks $\sigma$. Testing skips the noise and does exactly $\mu$.

**The critic** estimates the **value** $V(s)$: the return it expects from this moment
on. It never picks actions. It's there to say whether what just happened was better or
worse *than expected*, which is far more useful than the raw reward. A reward of 5 is
great from a spot worth 2 and terrible from a spot worth 50.

All agents share these two networks. 50 cars driving means 50 times the experience for
the same network, and every car is the same driver, give or take its random spread.

## Collect, then learn

PPO alternates two phases:

1. **Collect:** all agents act with the current network for a while (here, 128 decisions
   each). Each step's observation, action, its probability, the critic's value and the
   reward are kept.
2. **Learn:** compute an **advantage** for every step, update the actor and critic a few
   times on that batch (4 passes, in 4 minibatches), throw the batch away, go back to 1.

It throws the data away because the data describes the *old* policy. After an update,
the actions in it are no longer what the network would do.

## Advantage: better or worse than expected?

The **TD error** of one step compares what happened with what was expected:

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

**An example.** The critic says this moment is worth $V(s) = 20$. The car brakes; that
decision earns $r = 0.8$, and the critic values the next moment at $21$. With $\gamma = 0.99$:

$$\delta = 0.8 + 0.99 \times 21 - 20 = +1.59$$

Braking there went better than expected. Had it gone into the wall instead, the run ends
($V(s_{t+1})$ counts as 0) and a crash penalty comes off: $\delta = -10 - 20 = -30$.

One step's $\delta$ only looks one step ahead. **GAE** (generalized advantage estimation)
adds up the following ones too, fading by $\gamma\lambda$:

$$A_t = \delta_t + (\gamma\lambda)\,\delta_{t+1} + (\gamma\lambda)^2\,\delta_{t+2} + \dots$$

$\lambda = 0$ trusts the critic completely (low noise, but biased while the critic is
wrong). $\lambda = 1$ uses the actual rewards all the way (unbiased, noisy). $0.95$ is the
usual middle. The brain panel shows the last decision's $\delta$ as *last decision vs
expected*.

## The update

**The actor** makes actions with a positive advantage more likely and ones with a
negative advantage less likely. The **ratio** $\rho$ says how much more likely the action
is under the network being trained than under the one that collected the data:

$$\rho = \frac{\pi_{\text{new}}(a \mid s)}{\pi_{\text{old}}(a \mid s)}$$

Plain policy gradient maximizes $\rho A$. That's dangerous: one big step can wreck a
policy that took hours to learn, and then it collects bad data and can't recover. PPO's
fix is the **clip**:

$$L = \min\big(\rho A,\ \operatorname{clip}(\rho,\, 1-\epsilon,\, 1+\epsilon)\, A\big), \qquad \epsilon = 0.2$$

**Examples**, with $A > 0$ (a good action):

- $\rho = 1.1$: allowed, keep pushing it up.
- $\rho = 1.35$: already 35% more likely than before, past $1.2$: the clipped term wins
  the $\min$ and the push stops for this update.
- $\rho = 0.7$: it became *less* likely (other updates dragged it down); nothing stops
  the push back up.

So no action's probability moves by more than about 20% per update. That's the
"proximal" in PPO: lots of small, safe steps. The brain panel's *policy change* line
shows what share of steps hit the clip.

**The critic** simply moves $V(s)$ towards what actually came after
($A_t + V(s_t)$, a squared-error loss). Its *critic accuracy* line (explained variance)
is how much of the outcome it predicted: 1 is everything, 0 nothing, below 0 worse than
guessing the average.

A small **entropy bonus** rewards keeping the spread wide, so it doesn't stop exploring
before it has found anything.

Both networks are plain numpy here, backprop written out by hand: about 340 lines for a
complete PPO. The gradients are checked against finite differences.

## What we had to fix to make cars learn

A good lesson in how RL fails:

**1. Deciding 30 times a second.** At first the actor picked a fresh action every tick.
The steering noise changed every 1/30 s, so it averaged out to nothing before the car
could react: random steering couldn't discover anything. The cars learned full throttle
(that pays at once) and drove into the first bend, every time. The fix:
**decide every 4 ticks** and hold the action in between. Now a random try lasts long
enough to change where the car goes, and a crash is 4× fewer decisions back from its cause.

**2. Crashing was barely punished.** The car's reward is distance driven. A crash only
costs the reward it would have earned later, which, discounted, is small and vague. A
**crash penalty** (only the learner sees it; scores stay the same) makes the end of a run
clearly bad. Changing the reward to make learning easier is called **reward shaping**,
and it's powerful and risky: a model learns what you reward, not what you meant.

**3. Batch size.** Too few decisions per update makes each update noisy: it chases luck
instead of real patterns. More decisions per update means steadier steps, but fewer of
them. A bigger network can learn faster at first and then fall apart as its updates grow
too big. Stability is the hard part of RL.

## When the tracks change

PPO's random spread is learned too: as the policy gets confident, the gradient shrinks
it, and the cars try less. That's right while the tracks stay the same, and a trap when
they change. A spread tuned for loops is too small to stumble on what a hairpin needs,
a hard brake held for a second: small wobbles around "flat out" never get there, so no
car ever survives the hairpin, and PPO never sees braking pay off.

So when a curriculum changes the training maps (`maps_changed()` in
[ppo.py](ppo.py)), PPO widens its spread back to where it started
and drops Adam's momentum for it. It explores boldly again, and the gradient shrinks the
spread once more as it learns the new tracks. The cars' three-stage plan does this at
every stage change. Watch the spread's trend line in the brain panel jump at those rounds.

## Used in

- [Self-driving cars](../../scenarios/self_driving_cars/chapter.md): 50 cars share one network and learn as they drive.
- [Muscle walkers](../../scenarios/muscle_walkers/chapter.md): a human and a dog learn to walk, muscle by muscle.
- [Self-play](self_play.md): two PPOs, one per side of a game, as in [Tag](../../scenarios/tag/chapter.md).

## What the brain panel shows

`frontend/src/core/learners/network.tsx`, `PPOBrain`, top to bottom:

- **Policy network:** the shared actor, with what flows through it right now. Its
  outputs are the **means** of the bell curves it samples from.
- **What it chose:** for each control, the mean, the spread around it (the shaded band,
  ± one spread) and the value actually picked. In Test mode, *What it does*: just the
  mean, no randomness.
- **Controls:** the value it picked becomes a target. The bars show where the controls
  are, the white marks where it asked for them, so you see the pick turn into motion.
- **Critic:** its estimate of what's to come from here, and the last decision's
  $\delta$, *last decision vs expected*.
- **Learning:** progress to the next update, and trend lines for the spread (watch it
  jump at a curriculum change), how well the critic predicts, and how much each update
  changed the policy.
- **How each update works:** the steps of one update, in short.

## Things to try

| Change | What happens |
|---|---|
| `decide_every` 1 | Back to deciding every tick: watch it never learn to steer. |
| `crash_penalty` 0 | Crashing only costs future reward. Slower, sometimes stuck. |
| `clip` 0.5 | Bigger steps: faster, until an update wrecks the policy. |
| `init_std` 0.1 | Starts with little randomness: explores less, may never find the corners. |
| `entropy` 0.01 | Keeps exploring longer; the average stays further from best. |
| `gamma` 0.9 | Short-sighted: about 1 s ahead. Can it still brake in time? |

## In the code

`rllab/core/learners/ppo.py`, class `PPO`:

- `act`: samples $a = \mu + \sigma \cdot$ noise and holds it for `decide_every` ticks.
- `observe`: adds up the rewards while a decision is held, then stores the step; once it
  holds as many samples as `rollout` decisions of `agents` cars, it calls `_update`. When
  the cars drive all the round's tracks at once there's one row per car per track, so
  that takes fewer decisions, and each update still learns from the same number of steps.
- `_advantages`: GAE, backwards through the batch, per agent, cutting at every crash or
  finish (`terminated` stops the bootstrap, a time-out doesn't).
- `grads`: the clipped loss and its backprop by hand; `_step`: one Adam step.
- The brain panel is `PPOBrain` in `frontend/src/core/learners/network.tsx`.
