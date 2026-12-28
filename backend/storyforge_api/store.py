import sqlite3
import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class StoryStore:
    """Small SQLite store for local projects and writing documents."""

    def __init__(self, database_path: Path):
        self.database_path = database_path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self):
        connection = sqlite3.connect(self.database_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def connection(self):
        connection = self.connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self):
        with self.connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL DEFAULT 'chapter',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS documents_project_updated
                    ON documents(project_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS prompt_drafts (
                    id TEXT PRIMARY KEY,
                    project_id TEXT NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    idea TEXT NOT NULL,
                    fields_json TEXT NOT NULL,
                    assembled_prompt TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'draft',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    approved_at TEXT
                );
                CREATE INDEX IF NOT EXISTS prompt_drafts_project_updated
                    ON prompt_drafts(project_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS generation_runs (
                    id TEXT PRIMARY KEY,
                    prompt_id TEXT NOT NULL REFERENCES prompt_drafts(id) ON DELETE CASCADE,
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    model_iteration INTEGER,
                    max_new_tokens INTEGER NOT NULL,
                    temperature REAL NOT NULL,
                    top_k INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS generation_runs_prompt_created
                    ON generation_runs(prompt_id, created_at DESC);
                """
            )

    def create_project(self, name, description=""):
        project_id = str(uuid.uuid4())
        now = utc_now()
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO projects VALUES (?, ?, ?, ?, ?)",
                (project_id, name, description, now, now),
            )
        return self.get_project(project_id)

    def list_projects(self):
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM projects ORDER BY updated_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_project(self, project_id):
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM projects WHERE id = ?", (project_id,)
            ).fetchone()
        return dict(row) if row else None

    def create_document(self, project_id, title, content="", kind="chapter"):
        if not self.get_project(project_id):
            return None

        document_id = str(uuid.uuid4())
        now = utc_now()
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)",
                (document_id, project_id, title, content, kind, now, now),
            )
            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = ?",
                (now, project_id),
            )
        return self.get_document(document_id)

    def list_documents(self, project_id):
        if not self.get_project(project_id):
            return None
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM documents WHERE project_id = ? "
                "ORDER BY updated_at DESC",
                (project_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_document(self, document_id):
        with self.connection() as connection:
            row = connection.execute(
                "SELECT * FROM documents WHERE id = ?", (document_id,)
            ).fetchone()
        return dict(row) if row else None

    def update_document(self, document_id, title, content, kind):
        now = utc_now()
        with self.connection() as connection:
            result = connection.execute(
                "UPDATE documents SET title = ?, content = ?, kind = ?, "
                "updated_at = ? WHERE id = ?",
                (title, content, kind, now, document_id),
            )
            if result.rowcount == 0:
                return None
            connection.execute(
                "UPDATE projects SET updated_at = ? WHERE id = "
                "(SELECT project_id FROM documents WHERE id = ?)",
                (now, document_id),
            )
        return self.get_document(document_id)

    def create_prompt_draft(self, project_id, title, idea, fields, prompt):
        if not self.get_project(project_id):
            return None
        prompt_id = str(uuid.uuid4())
        now = utc_now()
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO prompt_drafts "
                "(id, project_id, title, idea, fields_json, assembled_prompt, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 'draft', ?, ?)",
                (prompt_id, project_id, title, idea, json.dumps(fields), prompt, now, now),
            )
            connection.execute("UPDATE projects SET updated_at = ? WHERE id = ?", (now, project_id))
        return self.get_prompt_draft(prompt_id)

    def _prompt_dict(self, row):
        if not row:
            return None
        prompt = dict(row)
        prompt["fields"] = json.loads(prompt.pop("fields_json"))
        prompt["generations"] = self.list_generations(prompt["id"])
        return prompt

    def list_prompt_drafts(self, project_id):
        if not self.get_project(project_id):
            return None
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM prompt_drafts WHERE project_id = ? ORDER BY updated_at DESC",
                (project_id,),
            ).fetchall()
        return [self._prompt_dict(row) for row in rows]

    def get_prompt_draft(self, prompt_id):
        with self.connection() as connection:
            row = connection.execute("SELECT * FROM prompt_drafts WHERE id = ?", (prompt_id,)).fetchone()
        return self._prompt_dict(row)

    def update_prompt_draft(self, prompt_id, title, idea, fields, prompt):
        now = utc_now()
        with self.connection() as connection:
            result = connection.execute(
                "UPDATE prompt_drafts SET title = ?, idea = ?, fields_json = ?, "
                "assembled_prompt = ?, status = 'draft', approved_at = NULL, updated_at = ? WHERE id = ?",
                (title, idea, json.dumps(fields), prompt, now, prompt_id),
            )
            if result.rowcount == 0:
                return None
        return self.get_prompt_draft(prompt_id)

    def approve_prompt_draft(self, prompt_id):
        now = utc_now()
        with self.connection() as connection:
            result = connection.execute(
                "UPDATE prompt_drafts SET status = 'approved', approved_at = ?, updated_at = ? WHERE id = ?",
                (now, now, prompt_id),
            )
            if result.rowcount == 0:
                return None
        return self.get_prompt_draft(prompt_id)

    def record_generation(self, prompt_id, document_id, model_iteration, max_new_tokens, temperature, top_k):
        generation_id = str(uuid.uuid4())
        now = utc_now()
        with self.connection() as connection:
            connection.execute(
                "INSERT INTO generation_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (generation_id, prompt_id, document_id, model_iteration, max_new_tokens, temperature, top_k, now),
            )
            connection.execute(
                "UPDATE prompt_drafts SET status = 'generated', updated_at = ? WHERE id = ?",
                (now, prompt_id),
            )
        return self.get_generation(generation_id)

    def list_generations(self, prompt_id):
        with self.connection() as connection:
            rows = connection.execute(
                "SELECT g.*, d.title AS document_title FROM generation_runs g "
                "JOIN documents d ON d.id = g.document_id WHERE g.prompt_id = ? ORDER BY g.created_at DESC",
                (prompt_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_generation(self, generation_id):
        with self.connection() as connection:
            row = connection.execute(
                "SELECT g.*, d.title AS document_title FROM generation_runs g "
                "JOIN documents d ON d.id = g.document_id WHERE g.id = ?", (generation_id,)
            ).fetchone()
        return dict(row) if row else None
