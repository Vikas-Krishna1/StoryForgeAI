# StoryForgeAI
# StoryForge

StoryForge is an AI-powered creative writing platform designed to help writers, storytellers, game developers, and worldbuilders create immersive narratives, memorable characters, and dynamic fictional worlds.

Built on a custom GPT-style language model developed from scratch using PyTorch, StoryForge aims to provide a specialized storytelling experience that goes beyond traditional text generation by maintaining character consistency, tracking world lore, and assisting with long-form narrative development.

## Vision

The goal of StoryForge is to become an intelligent creative companion capable of helping users:

* Generate original stories and novels
* Create detailed character profiles
* Build fictional worlds and lore databases
* Design dialogue and character interactions
* Develop story arcs and plot structures
* Maintain continuity across long narratives
* Assist game developers with quest and lore generation
* Support collaborative storytelling projects

## Planned Features

### Character Management

* Persistent character profiles
* Personality tracking
* Relationship mapping
* Character growth and progression
* Dialogue style consistency

### Worldbuilding System

* Kingdom, city, and faction creation
* Historical timelines
* Magic systems and power structures
* Cultural and political lore
* Interactive world encyclopedia

### Story Generation

* Chapter generation
* Scene generation
* Plot suggestions
* Conflict generation
* Story continuation assistance

### AI Writing Assistant

* Writer's block support
* Grammar and style suggestions
* Tone adjustments
* Narrative pacing analysis
* Dialogue improvement

### Memory and Continuity

* Long-term story memory
* Character consistency tracking
* Lore validation
* Timeline management
* Continuity error detection

## Technology Stack

### Artificial Intelligence

* Python
* PyTorch
* Custom GPT-Style Transformer Architecture
* Byte Pair Encoding (BPE) Tokenization

### Backend (Planned)

* FastAPI
* PostgreSQL
* Redis

### Frontend (Planned)

* React
* Next.js
* Tailwind CSS

### Infrastructure (Planned)

* Docker
* Cloud GPU Training
* REST API Services

## Application Layout

* `backend/storyforge_api/` — local FastAPI service, SQLite project storage, and model generation endpoint
* `frontend/` — Next.js writing studio for projects, prompt review, story generation, and chapters
* `scripts/` — dataset preparation and encoding utilities
* `training.py` — transformer training and checkpoint management
* `chatbot.py` — command-line inference interface

Run the local API from the repository root with:

```sh
uvicorn --app-dir backend storyforge_api.main:app --reload
```

The writing flow is idea → prompt draft → writer review and approval → story
generation → edit and save as a chapter. The API loads the configured StoryForge
checkpoint at startup and stores local projects and chapters in `storyforge.db`.
In another terminal, run
`cd frontend && npm install && npm run dev` to start the writing studio at
`http://127.0.0.1:3000`. The interactive API reference is available at
`http://127.0.0.1:8000/docs`.

## Current Development

StoryForge is currently in active development.

The foundation language model includes:

* Transformer-based architecture
* Multi-head self-attention
* Positional embeddings
* Custom-trained tokenizer
* Large-scale corpus training
* Interactive text generation

Future versions will expand beyond basic language modeling to include specialized storytelling systems, memory mechanisms, and narrative intelligence.

## Project Goals

StoryForge is being developed as both a learning project and a production-ready AI storytelling platform that demonstrates:

* Machine Learning Engineering
* Natural Language Processing
* Large Language Model Development
* Full-Stack Software Engineering
* Creative AI Systems
* Scalable Application Architecture

## Author

Vikas Krishna

Computer Science Student | AI Developer | Software Engineer

Building intelligent tools that empower creativity through artificial intelligence.
