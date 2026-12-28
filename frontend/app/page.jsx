"use client";

import { useEffect, useMemo, useState } from "react";

const API_URL = process.env.NEXT_PUBLIC_STORYFORGE_API_URL || "http://127.0.0.1:8000";

async function request(path, options = {}) {
  const response = await fetch(`${API_URL}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });

  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail || `Request failed (${response.status})`);
  }

  return response.status === 204 ? null : response.json();
}

function Icon({ name, size = 18 }) {
  const shared = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.7,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": true,
  };

  const paths = {
    plus: <><path d="M12 5v14" /><path d="M5 12h14" /></>,
    book: <><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v17H6.5A2.5 2.5 0 0 1 4 17.5z" /><path d="M4 17.5A2.5 2.5 0 0 1 6.5 15H20" /><path d="M8 7h7" /></>,
    file: <><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" /><path d="M14 2v6h6M8 13h8M8 17h8" /></>,
    sparkle: <><path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z" /><path d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8z" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    chevron: <path d="m9 18 6-6-6-6" />,
    cloud: <><path d="M7.5 18H17a4 4 0 0 0 .4-8A6 6 0 0 0 6 8.5 4.75 4.75 0 0 0 7.5 18Z" /><path d="m9 13 2 2 4-4" /></>,
  };

  return <svg {...shared}>{paths[name]}</svg>;
}

function formatDate(value) {
  if (!value) return "";
  return new Intl.DateTimeFormat("en", { month: "short", day: "numeric" }).format(new Date(value));
}

export default function WritingStudio() {
  const [projects, setProjects] = useState([]);
  const [documents, setDocuments] = useState([]);
  const [promptDrafts, setPromptDrafts] = useState([]);
  const [project, setProject] = useState(null);
  const [document, setDocument] = useState(null);
  const [apiStatus, setApiStatus] = useState("checking");
  const [saveStatus, setSaveStatus] = useState("Saved");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [idea, setIdea] = useState("");
  const [genre, setGenre] = useState("");
  const [tone, setTone] = useState("");
  const [setting, setSetting] = useState("");
  const [characters, setCharacters] = useState("");
  const [conflict, setConflict] = useState("");
  const [constraints, setConstraints] = useState("");
  const [promptDraft, setPromptDraft] = useState("");
  const [promptId, setPromptId] = useState(null);
  const [promptHistory, setPromptHistory] = useState([]);
  const [promptStatus, setPromptStatus] = useState("draft");

  const wordCount = useMemo(() => {
    const content = document?.content?.trim();
    return content ? content.split(/\s+/).length : 0;
  }, [document?.content]);

  useEffect(() => {
    let active = true;
    request("/api/health")
      .then(() => {
        if (active) setApiStatus("connected");
        return request("/api/projects");
      })
      .then((items) => {
        if (!active) return;
        setProjects(items);
        if (items.length) selectProject(items[0]);
      })
      .catch((reason) => {
        if (active) {
          setApiStatus("offline");
          setError(reason.message);
        }
      });
    return () => { active = false; };
    // Load once; project selection is handled by the event below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!document || saveStatus !== "Unsaved changes") return undefined;
    const snapshot = document;
    const timer = setTimeout(async () => {
      setSaveStatus("Saving…");
      try {
        const saved = await request(`/api/documents/${snapshot.id}`, {
          method: "PUT",
          body: JSON.stringify(snapshot),
        });
        setDocuments((items) => items.map((item) => item.id === saved.id ? saved : item));
        setDocument((current) => current?.id === saved.id ? saved : current);
        setSaveStatus("Saved");
      } catch (reason) {
        setSaveStatus("Save failed");
        setError(reason.message);
      }
    }, 700);
    return () => clearTimeout(timer);
  }, [document, saveStatus]);

  async function selectProject(nextProject) {
    setProject(nextProject);
    setDocument(null);
    setPromptId(null);
    setPromptDraft("");
    setPromptHistory([]);
    setError("");
    try {
      const [items, prompts] = await Promise.all([
        request(`/api/projects/${nextProject.id}/documents`),
        request(`/api/projects/${nextProject.id}/prompts`),
      ]);
      setDocuments(items);
      setPromptDrafts(prompts);
      if (items.length) {
        setDocument(items[0]);
        setSaveStatus("Saved");
      }
    } catch (reason) {
      setError(reason.message);
    }
  }

  async function createProject() {
    const name = window.prompt("Name your story project");
    if (!name?.trim()) return;
    setError("");
    try {
      const created = await request("/api/projects", {
        method: "POST",
        body: JSON.stringify({ name: name.trim() }),
      });
      setProjects((items) => [created, ...items]);
      await selectProject(created);
    } catch (reason) {
      setError(reason.message);
    }
  }

  async function createDocument() {
    if (!project) return;
    setError("");
    try {
      const created = await request(`/api/projects/${project.id}/documents`, {
        method: "POST",
        body: JSON.stringify({ title: `Chapter ${documents.length + 1}`, content: "", kind: "chapter" }),
      });
      setDocuments((items) => [created, ...items]);
      setDocument(created);
      setSaveStatus("Saved");
    } catch (reason) {
      setError(reason.message);
    }
  }

  async function buildPrompt() {
    if (!idea.trim() || !project || busy) return;
    setError("");
    try {
      const result = await request("/api/prompts/build", {
        method: "POST",
        body: JSON.stringify({ project_id: project.id, idea, genre, tone, setting, characters, conflict, constraints }),
      });
      setPromptId(result.id);
      setPromptStatus(result.status);
      setPromptDraft(result.assembled_prompt);
      setPromptHistory(result.generations || []);
      setPromptDrafts((items) => [result, ...items.filter((item) => item.id !== result.id)]);
    } catch (reason) {
      setError(reason.message);
    }
  }

  async function generateStory() {
    if (!promptDraft.trim() || !promptId || promptStatus !== "approved" || busy) return;
    setBusy(true);
    setError("");
    try {
      const result = await request(`/api/prompts/${promptId}/generate`, {
        method: "POST",
        body: JSON.stringify({
          max_new_tokens: 240,
          temperature: 0.8,
          top_k: 50,
        }),
      });
      const created = result.document;
      setDocuments((items) => [created, ...items]);
      setDocument(created);
      setSaveStatus("Saved");
      setPromptHistory(result.prompt.generations || []);
      setPromptStatus(result.prompt.status);
      setPromptDrafts((items) => [result.prompt, ...items.filter((item) => item.id !== result.prompt.id)]);
    } catch (reason) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  function openPrompt(item) {
    setPromptId(item.id);
    setPromptStatus(item.status);
    setIdea(item.idea);
    setGenre(item.fields?.genre || "");
    setTone(item.fields?.tone || "");
    setSetting(item.fields?.setting || "");
    setCharacters(item.fields?.characters || "");
    setConflict(item.fields?.conflict || "");
    setConstraints(item.fields?.constraints || "");
    setPromptDraft(item.assembled_prompt);
    setPromptHistory(item.generations || []);
    setError("");
  }

  async function savePromptDraft() {
    if (!promptId || !promptDraft.trim()) return;
    try {
      const saved = await request(`/api/prompts/${promptId}`, {
        method: "PUT",
        body: JSON.stringify({
          title: idea.trim().split(/\s+/).slice(0, 8).join(" ").slice(0, 72) || "Story prompt",
          idea, fields: { genre, tone, setting, characters, conflict, constraints }, assembled_prompt: promptDraft,
        }),
      });
      setPromptDrafts((items) => [saved, ...items.filter((item) => item.id !== saved.id)]);
      setPromptHistory(saved.generations || []);
      setPromptStatus("draft");
    } catch (reason) { setError(reason.message); }
  }

  async function approvePrompt() {
    if (!promptId || !promptDraft.trim() || busy) return;
    setError("");
    try {
      await request(`/api/prompts/${promptId}`, {
        method: "PUT",
        body: JSON.stringify({
          title: idea.trim().split(/\s+/).slice(0, 8).join(" ").slice(0, 72) || "Story prompt",
          idea, fields: { genre, tone, setting, characters, conflict, constraints }, assembled_prompt: promptDraft,
        }),
      });
      const approved = await request(`/api/prompts/${promptId}/approve`, { method: "POST", body: JSON.stringify({}) });
      setPromptStatus(approved.status);
      setPromptDrafts((items) => [approved, ...items.filter((item) => item.id !== approved.id)]);
    } catch (reason) { setError(reason.message); }
  }

  function updateDocument(field, value) {
    setDocument((current) => current ? { ...current, [field]: value } : current);
    setSaveStatus("Unsaved changes");
  }

  return (
    <main className="studio-shell">
      <aside className="sidebar">
        <a className="brand" href="#home" aria-label="StoryForge home">
          <span className="brand-mark">S</span>
          <span><strong>StoryForge</strong><small>WRITING STUDIO</small></span>
        </a>

        <div className="sidebar-section project-heading">
          <span>YOUR PROJECTS</span>
          <button className="icon-button" onClick={createProject} aria-label="Create project" title="Create project">
            <Icon name="plus" size={17} />
          </button>
        </div>
        <div className="project-list">
          {projects.length ? projects.map((item) => (
            <button
              className={`project-row ${project?.id === item.id ? "selected" : ""}`}
              key={item.id}
              onClick={() => selectProject(item)}
            >
              <span className="project-dot" />
              <span className="project-name">{item.name}</span>
              <Icon name="chevron" size={15} />
            </button>
          )) : <p className="sidebar-empty">Your stories will live here.</p>}
        </div>

        <div className="sidebar-section doc-heading">
          <span>MANUSCRIPT</span>
          <button className="icon-button" onClick={createDocument} disabled={!project} aria-label="Add chapter" title="Add chapter">
            <Icon name="plus" size={17} />
          </button>
        </div>
        <div className="document-list">
          {documents.map((item) => (
            <button
              className={`document-row ${document?.id === item.id ? "active" : ""}`}
              key={item.id}
              onClick={() => { setDocument(item); setSaveStatus("Saved"); setError(""); }}
            >
              <Icon name="file" size={16} />
              <span>{item.title}</span>
            </button>
          ))}
          {project && documents.length === 0 && <p className="sidebar-empty">No chapters yet.</p>}
        </div>

        <div className="sidebar-section prompt-heading"><span>PROMPT DRAFTS</span></div>
        <div className="document-list prompt-list">
          {promptDrafts.map((item) => (
            <button className={`document-row ${promptId === item.id ? "active" : ""}`} key={item.id} onClick={() => openPrompt(item)}>
              <Icon name="sparkle" size={15} /><span>{item.title}</span>
              <small className={`draft-status ${item.status}`}>{item.status}</small>
            </button>
          ))}
          {project && promptDrafts.length === 0 && <p className="sidebar-empty">Built prompts will be saved here.</p>}
        </div>

        <div className="sidebar-footer">
          <span className={`status-light ${apiStatus}`} />
          <span>{apiStatus === "connected" ? "Model connected" : apiStatus === "checking" ? "Connecting…" : "API offline"}</span>
        </div>
      </aside>

      <section className="work-area">
        <header className="topbar">
          <div className="breadcrumb">
            <span>{project?.name || "Untitled project"}</span>
            <span className="slash">/</span>
            <strong>{document?.title || "New chapter"}</strong>
          </div>
          <div className="topbar-right">
            <span className="save-state"><Icon name="cloud" size={17} />{saveStatus}</span>
            <button className="new-chapter-button" onClick={createDocument} disabled={!project}>
              <Icon name="plus" size={16} /> New chapter
            </button>
          </div>
        </header>

        <div className="workspace-grid">
          <section className="editor-panel">
            {document ? (
              <>
                <div className="editor-kicker">{document.kind.toUpperCase()} <span>·</span> {formatDate(document.updated_at)}</div>
                <input
                  className="title-input"
                  aria-label="Chapter title"
                  value={document.title}
                  onChange={(event) => updateDocument("title", event.target.value)}
                  placeholder="Chapter title"
                />
                <textarea
                  className="writing-area"
                  aria-label="Chapter text"
                  value={document.content}
                  onChange={(event) => updateDocument("content", event.target.value)}
                  placeholder="The first line is waiting for you…"
                  spellCheck="true"
                />
                <div className="editor-footer">
                  <span>{wordCount.toLocaleString()} words</span>
                  <span>Changes save automatically</span>
                </div>
              </>
            ) : (
              <div className="empty-editor">
                <div className="empty-icon"><Icon name="book" size={28} /></div>
                <p className="eyebrow">YOUR NEXT CHAPTER</p>
                <h1>{project ? "Start with a blank page." : "Make room for a new story."}</h1>
                <p>{project ? "Create a chapter and begin wherever the story takes you." : "Create a project to gather your chapters and ideas."}</p>
                <button className="primary-button" onClick={project ? createDocument : createProject}>
                  <Icon name="plus" size={17} /> {project ? "Create first chapter" : "Create a project"}
                </button>
              </div>
            )}
          </section>

          <aside className="writing-tools">
            <div className="tools-title">
              <span className="tools-mark"><Icon name="sparkle" size={17} /></span>
              <div><strong>Story Prompt Builder</strong><small>Shape the idea before generation</small></div>
            </div>
            <div className="tool-card">
              <div className="tool-card-icon"><Icon name="sparkle" size={17} /></div>
              <h2>Start with your idea</h2>
              <p>Add the pieces that matter. StoryForge will assemble a prompt for you to review before it writes.</p>
              <label className="direction-label" htmlFor="story-idea">Story idea</label>
              <textarea
                id="story-idea"
                className="direction-input"
                value={idea}
                onChange={(event) => { setIdea(event.target.value); setPromptStatus("draft"); }}
                placeholder="A cartographer discovers that one island moves each night…"
                maxLength={4000}
                disabled={busy}
              />
              <div className="prompt-fields">
                <label>Genre<input value={genre} onChange={(event) => { setGenre(event.target.value); setPromptStatus("draft"); }} placeholder="Fantasy, mystery…" disabled={busy} /></label>
                <label>Tone<input value={tone} onChange={(event) => { setTone(event.target.value); setPromptStatus("draft"); }} placeholder="Warm, suspenseful…" disabled={busy} /></label>
                <label>Setting<textarea value={setting} onChange={(event) => { setSetting(event.target.value); setPromptStatus("draft"); }} placeholder="Where and when?" disabled={busy} /></label>
                <label>Characters<textarea value={characters} onChange={(event) => { setCharacters(event.target.value); setPromptStatus("draft"); }} placeholder="Who matters in this story?" disabled={busy} /></label>
                <label>Conflict<textarea value={conflict} onChange={(event) => { setConflict(event.target.value); setPromptStatus("draft"); }} placeholder="What stands in their way?" disabled={busy} /></label>
                <label>Must include or avoid<textarea value={constraints} onChange={(event) => { setConstraints(event.target.value); setPromptStatus("draft"); }} placeholder="Details, boundaries, or ending notes" disabled={busy} /></label>
              </div>
              <button className="generate-button build-prompt-button" onClick={buildPrompt} disabled={!idea.trim() || busy || apiStatus !== "connected"}>
                <Icon name="file" size={16} /> Build prompt
              </button>
              {promptDraft && (
                <div className="prompt-review">
                  <div className="review-heading"><span className="review-step">02</span><div><strong>Review your prompt</strong><small>Edit anything before approval.</small></div></div>
                  <textarea
                    className="prompt-review-text"
                    aria-label="Review and edit the story prompt"
                    value={promptDraft}
                    onChange={(event) => { setPromptDraft(event.target.value); setPromptStatus("draft"); }}
                  />
                  <button className="save-prompt-button" onClick={savePromptDraft} disabled={busy}>Save prompt draft</button>
                  {promptHistory.length > 0 && <div className="generation-history">
                    <strong>Generation history</strong>
                    {promptHistory.map((run) => <button key={run.id} onClick={() => {
                      const chapter = documents.find((item) => item.id === run.document_id);
                      if (chapter) { setDocument(chapter); setSaveStatus("Saved"); }
                    }}><span>{run.document_title}</span><small>{formatDate(run.created_at)} · {run.max_new_tokens} tokens</small></button>)}
                  </div>}
                  {promptStatus !== "approved" ? (
                    <button className="generate-button approve-button" onClick={approvePrompt} disabled={!project || !promptId || busy || apiStatus !== "connected"}>
                      <Icon name="check" size={17} /> Approve reviewed prompt
                    </button>
                  ) : (
                    <button className="generate-button approve-button" onClick={generateStory} disabled={!project || busy || apiStatus !== "connected"}>
                      {busy ? <span className="spinner" /> : <Icon name="sparkle" size={17} />}
                      {busy ? "Generating story…" : "Generate story"}
                    </button>
                  )}
                </div>
              )}
              <div className="tool-note">The generated story is saved as a new chapter for you to edit.</div>
            </div>
            <div className="model-note">
              <span className="model-note-icon"><Icon name="check" size={16} /></span>
              <p><strong>You stay in control.</strong><br />Review the prompt first, then edit the generated chapter.</p>
            </div>
            {error && <div className="error-note" role="status">{error}</div>}
          </aside>
        </div>

        <footer className="statusbar">
          <span><span className={`status-light ${apiStatus}`} /> {apiStatus === "connected" ? "StoryForge is ready" : "Waiting for the local API"}</span>
          <span>Local workspace <span className="status-divider">·</span> Private by default</span>
        </footer>
      </section>
    </main>
  );
}
