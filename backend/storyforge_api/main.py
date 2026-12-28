import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from storyforge_api.generator import StoryGenerator
from storyforge_api.store import StoryStore


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = Path(
    os.getenv(
        "STORYFORGE_CHECKPOINT",
        ROOT / "storytelling_data/mixed_checkpoints/cleaned_openweb_lr5e6/best_model.pt",
    )
)
TOKENIZER_PATH = Path(os.getenv("STORYFORGE_TOKENIZER", ROOT / "tokenizer.json"))
DATABASE_PATH = Path(os.getenv("STORYFORGE_DATABASE", ROOT / "storyforge.db"))


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)


class DocumentCreate(BaseModel):
    title: str = Field(min_length=1, max_length=240)
    content: str = Field(default="", max_length=500_000)
    kind: str = Field(default="chapter", pattern="^(chapter|scene|note)$")


class DocumentUpdate(DocumentCreate):
    pass


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=40_000)
    max_new_tokens: int = Field(default=160, ge=1, le=512)
    temperature: float = Field(default=0.8, gt=0, le=2)
    top_k: int = Field(default=50, ge=1, le=32000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = StoryStore(DATABASE_PATH)
    app.state.generator = StoryGenerator(CHECKPOINT_PATH, TOKENIZER_PATH)
    yield


app = FastAPI(title="StoryForge API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    generator = getattr(app.state, "generator", None)
    return {
        "status": "ok" if generator else "starting",
        "model_iteration": generator.iteration if generator else None,
        "device": str(generator.device) if generator else None,
    }


@app.get("/api/projects")
def list_projects():
    return app.state.store.list_projects()


@app.post("/api/projects", status_code=201)
def create_project(project: ProjectCreate):
    return app.state.store.create_project(project.name, project.description)


@app.get("/api/projects/{project_id}")
def get_project(project_id: str):
    project = app.state.store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found.")
    return project


@app.get("/api/projects/{project_id}/documents")
def list_documents(project_id: str):
    documents = app.state.store.list_documents(project_id)
    if documents is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return documents


@app.post("/api/projects/{project_id}/documents", status_code=201)
def create_document(project_id: str, document: DocumentCreate):
    created = app.state.store.create_document(
        project_id, document.title, document.content, document.kind
    )
    if not created:
        raise HTTPException(status_code=404, detail="Project not found.")
    return created


@app.get("/api/documents/{document_id}")
def get_document(document_id: str):
    document = app.state.store.get_document(document_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found.")
    return document


@app.put("/api/documents/{document_id}")
def update_document(document_id: str, document: DocumentUpdate):
    updated = app.state.store.update_document(
        document_id, document.title, document.content, document.kind
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Document not found.")
    return updated


@app.post("/api/generate")
def generate(request: GenerateRequest):
    try:
        text = app.state.generator.generate(
            request.prompt,
            request.max_new_tokens,
            request.temperature,
            request.top_k,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "text": text,
        "model_iteration": app.state.generator.iteration,
        "max_context_tokens": 512,
    }
