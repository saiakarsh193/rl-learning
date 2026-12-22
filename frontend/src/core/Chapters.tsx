// The learning notebook, rendered with math (KaTeX), in three groups:
//   the overview     rllab/core/chapter.md (slug "lab"), start here
//   projects         one per scenario, rllab/scenarios/<key>/chapter.md: the story
//   models           one per technique, rllab/core/learners/<learner>.md: how it works
// The docs are plain Markdown that read the same on GitHub, so they link to each other
// by relative path: [PPO](../../core/learners/ppo.md) jumps to that doc here, and a link
// with ?project=self-driving-cars.ppo opens that model's run (on GitHub: the model's doc).

import "katex/dist/katex.min.css";
import { useEffect, useMemo, useRef, useState } from "react";
import Markdown, { defaultUrlTransform } from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { api, type Chapter } from "./api";
import { Icon } from "./controls";

type Props = { slug: string; onSlug: (slug: string) => void; onOpenProject: (id: string) => void };

/** A relative link in a doc, resolved against the doc's own path in the repo. */
function resolveLink(href: string, from: string): { path: string; project?: string } | null {
  if (/^[a-z][a-z0-9+.-]*:/i.test(href) || href.startsWith("#") || href.startsWith("/")) return null;
  const [file, query = ""] = href.split("#")[0].split("?");
  const parts = from.split("/").slice(0, -1);
  for (const seg of file.split("/")) {
    if (seg === "..") parts.pop();
    else if (seg && seg !== ".") parts.push(seg);
  }
  return { path: parts.join("/"), project: new URLSearchParams(query).get("project") ?? undefined };
}

export function Chapters({ slug, onSlug, onOpenProject }: Props) {
  const [list, setList] = useState<Chapter[]>([]);
  const [chapter, setChapter] = useState<Chapter | null>(null);

  useEffect(() => {
    api.chapters().then(setList);
  }, []);

  useEffect(() => {
    api.chapter(slug).then((c) => {
      setChapter(c);
      window.scrollTo(0, 0); // a new chapter starts at its top
    }, () => onSlug("lab"));
  }, [slug]);

  // The app re-renders on every live frame (~30 a second). Build the chapter's DOM only
  // when its text changes, or every frame replaces the links and no click ever lands.
  const nav = useRef({ onSlug, onOpenProject });
  nav.current = { onSlug, onOpenProject };
  const body = useMemo(() => chapter?.body ? (
    <Markdown
      remarkPlugins={[remarkGfm, remarkMath]}
      rehypePlugins={[rehypeKatex]}
      urlTransform={defaultUrlTransform}
      components={{
        // A picture next to the chapter file: ![caption](images/x.svg)
        img: ({ src, alt }) => (
          <figure className="chapter-figure">
            <img src={typeof src === "string" && src.startsWith("images/") ? `/api/chapters/${chapter.slug}/${src}` : src} alt={alt ?? ""} />
            {alt && <figcaption>{alt}</figcaption>}
          </figure>
        ),
        a: ({ href, children }) => {
          const r = href && chapter.path ? resolveLink(href, chapter.path) : null;
          if (r?.project) {
            const id = r.project;
            return (
              <a className="project-link" role="link" tabIndex={0} title="Open this model's page in the Lab"
                onClick={() => nav.current.onOpenProject(id)}>
                {children}<span className="open-badge">open ↗</span>
              </a>
            );
          }
          const doc = r && list.find((c) => c.path === r.path);
          if (doc) {
            return <a className="chapter-link" role="link" tabIndex={0} onClick={() => nav.current.onSlug(doc.slug)}>{children}</a>;
          }
          if (r) return <span className="file-ref" title={`${r.path}, in the code`}>{children}</span>; // a code file
          return <a href={href} target="_blank" rel="noreferrer">{children}</a>;
        },
      }}
    >
      {chapter.body}
    </Markdown>
  ) : null, [chapter, list]);

  const scenarios = list.filter((c) => c.kind === "scenario");
  const models = list.filter((c) => c.kind === "model");
  const overview = list.find((c) => c.kind === "overview");
  const entry = (c: Chapter, num: string) => (
    <button key={c.slug} className={c.slug === slug ? "on" : ""} onClick={() => onSlug(c.slug)}>
      <span className="num">{num}</span>
      <span><b>{c.title}</b><small>{c.summary}</small></span>
    </button>
  );

  return (
    <div className="chapters">
      <nav className="chapter-list">
        {overview && (
          <button className={overview.slug === slug ? "on" : ""} onClick={() => onSlug(overview.slug)}>
            <span className="num"><Icon name="book" size={14} /></span>
            <span><b>{overview.title}</b><small>{overview.summary}</small></span>
          </button>
        )}
        {scenarios.length > 0 && <h3>Projects <span>what they do</span></h3>}
        {scenarios.map((c, i) => entry(c, String(i + 1).padStart(2, "0")))}
        {models.length > 0 && <h3>Models <span>how each technique works</span></h3>}
        {models.map((c, i) => entry(c, `M${i + 1}`))}
      </nav>
      <article className="chapter">
        {chapter && chapter.projects.length > 0 && (
          <div className="chapter-project">
            <span>
              {chapter.kind === "model" ? "Used by" : `This chapter explains ${chapter.projects.length > 1 ? "these models" : "the model"}:`}{" "}
              {chapter.projects.map((p, i) => <b key={p.id}>{i ? ", " : ""}{p.name}</b>)}
            </span>
            {chapter.projects.map((p) => (
              <button key={p.id} className="btn primary" onClick={() => onOpenProject(p.id)}>
                <Icon name="arrow" /> Open {p.name}
              </button>
            ))}
          </div>
        )}
        {body ?? <p className="muted">Loading…</p>}
        {chapter?.kind === "overview" && scenarios.length > 0 && (
          <section className="scenario-cards">
            <h2>The projects</h2>
            <div className="cards">
              {scenarios.map((c, i) => (
                <div key={c.slug} className="scenario-card">
                  <span className="num">{String(i + 1).padStart(2, "0")}</span>
                  <h3>{c.title}</h3>
                  <p>{c.summary}</p>
                  <div className="actions">
                    <button className="btn secondary" onClick={() => onSlug(c.slug)}><Icon name="book" /> Read the chapter</button>
                    {c.projects.map((p) => (
                      <button key={p.id} className="btn ghost" onClick={() => onOpenProject(p.id)}>
                        <Icon name="arrow" /> {p.name}
                      </button>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}
      </article>
    </div>
  );
}
