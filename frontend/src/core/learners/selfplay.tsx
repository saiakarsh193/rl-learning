// Self-play's panel: two networks, one per side. It shows the selected player's side (the
// same actor and critic as PPO's panel), and who plays whom in this round's games.

import type { BrainProps } from "../views";
import { PPOBrain } from "./network";

type Match = { side: number; round: number } | null; // that side is played by its copy from that round
type State = { side: number; sides: string[]; past: number | null; copies: number[]; matches: Match[]; explore: boolean };

/** "today's chasers against runners from round 40" */
export function matchLabel(sides: string[], m: Match): string {
  if (!m) return `${sides[0]}s against ${sides[1]}s, both as they are today`;
  const other = 1 - m.side;
  return `today's ${sides[other]}s against ${sides[m.side]}s from round ${m.round}`;
}

export function SelfPlayBrain({ info, snap, spec }: BrainProps) {
  const b = snap.brain as State;
  if (!b?.sides) return <div className="brain muted">Waiting for the first frame…</div>;
  const noun = b.sides[b.side];
  const games = b.matches.length;
  const past = b.matches.filter(Boolean).length;
  return (
    <>
      <div className="brain sp-head">
        <section>
          <h4>The {noun}s' brain <span className="muted">· each side has its own; click a player to switch</span></h4>
          {b.explore && games > 0 && (
            <ul className="sp-games">
              {b.matches.map((m, g) => (
                <li key={g} className={g === snap.leg ? "on" : ""}><span>{snap.legs[g]}</span>{matchLabel(b.sides, m)}</li>
              ))}
            </ul>
          )}
          <p className="muted small">
            {b.past != null
              ? <>This {noun} is played by an <b>old copy</b> from round {b.past}. It doesn't learn: it's here so today's {b.sides[1 - b.side]}s
                don't forget how to beat it.</>
              : b.explore
                ? <>{past ? `${past} of ${games} games are against an older copy of one side.` : "Every game is today against today."}{" "}
                  {b.copies.length ? `Copies kept: ${b.copies.length}, from round ${b.copies[0]} to ${b.copies[b.copies.length - 1]}.` : "The first copies are kept after round 1."}</>
                : <>Testing: nobody learns, and nobody acts at random.</>}
          </p>
        </section>
      </div>
      <PPOBrain spec={spec} snap={snap} info={{ ...info, world_desc: { ...info.world_desc, agent_noun: noun } }} />
    </>
  );
}
