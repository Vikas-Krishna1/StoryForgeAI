# StoryForgeAI

**A GPT-style language model and full-stack AI storytelling platform built with PyTorch, FastAPI, and Next.js.**

StoryForgeAI is an AI-powered creative writing application backed by a custom causal Transformer language model developed from scratch in PyTorch. The project combines language-model engineering with a full-stack writing environment designed to help users develop stories, organize chapters, and generate narrative content.

The project covers the model-development lifecycle: tokenizer construction, dataset preparation, model training, inference, API integration, and application development.

## Overview

StoryForgeAI brings together two components:

- **Custom language model:** A GPT-style causal Transformer trained on OpenWebText using a custom Byte Pair Encoding (BPE) tokenizer.
- **Writing application:** A web-based studio that connects the model to a structured storytelling workflow through a FastAPI backend and Next.js frontend.

## Key Features

### Custom Transformer

- GPT-style causal Transformer implemented in PyTorch.
- 8 Transformer blocks.
- 512-dimensional token embeddings.
- 512-token context window.
- Multi-head self-attention and positional embeddings.
- Custom 32,000-token BPE vocabulary.
- Training and validation data split.
- AdamW optimization and dropout regularization.
- Memory-mapped dataset processing.
- Apple Silicon Metal Performance Shaders (MPS) training optimization.
- Model checkpointing and inference support.

### Training Results

| Metric | Result |
|---|---:|
| Training corpus | 100,000 OpenWebText documents |
| Training / validation split | 90% / 10% |
| BPE vocabulary | 32,000 tokens |
| Transformer blocks | 8 |
| Embedding dimension | 512 |
| Context window | 512 tokens |
| Training iterations | 70,000+ |
| Validation loss | 4.14 |

### Writing Studio

- Story and project management.
- Structured prompt construction.
- Writer-reviewed prompt workflow.
- AI-assisted story generation.
- Chapter editing and management.
- Persistent project and chapter storage.
- Autosave support.
- API-backed application architecture.

## System Architecture

```text
                 WRITING APPLICATION
                         |
                         v
                Next.js Frontend
                         |
                         v
                 FastAPI Backend
                         |
             +-----------+-----------+
             |                       |
             v                       v
       Project Storage        Model Inference
             |                       |
             v                       v
       SQLite Database       Custom Transformer
                                     |
                                     v
                              Generated Text
                                     |
                                     v
                             Writing Studio
```

## Technology Stack

| Layer | Technologies |
|---|---|
| Machine Learning | PyTorch, custom Transformer, BPE |
| Model Training | AdamW, dropout, MPS |
| Backend | Python, FastAPI, Uvicorn |
| Frontend | Next.js, React |
| Database | SQLite |
| Development | Git, GitHub, Python virtual environments |

## Performance Benchmark

The deployed application was evaluated using a five-request HTTP benchmark.

| Metric | Result |
|---|---:|
| Successful requests | 5 / 5 |
| HTTP success rate | 100% |
| Average latency | 3.024 seconds |
| Minimum latency | 2.864 seconds |
| Maximum latency | 3.266 seconds |
| Approximate throughput | 7.94 tokens/second |

These results represent the measured five-run benchmark, not a large-scale load or concurrency test.

## Running Locally

### Prerequisites

- Python 3
- Node.js and npm
- Git

### 1. Clone the repository

```bash
git clone https://github.com/Vikas-Krishna1/StoryForgeAI.git
cd StoryForgeAI
```

### 2. Create a project-specific Python environment

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install the Python dependencies required by the backend and model from the project's dependency definitions.

### 3. Start the backend

From the repository root:

```bash
uvicorn --app-dir backend storyforge_api.main:app --reload
```

The API documentation is available at:

```text
http://127.0.0.1:8000/docs
```

### 4. Start the frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

The writing studio is available at:

```text
http://127.0.0.1:3000
```

**Model checkpoint:** The API expects the configured StoryForge model checkpoint to be available at its configured location. Model weights and training artifacts may need to be obtained or generated separately.

## Engineering Focus

This project demonstrates practical experience with:

- Transformer architecture and causal language modeling.
- Tokenization and dataset preparation.
- Deep learning training and inference.
- GPU-accelerated model development on Apple Silicon.
- REST API development and backend integration.
- Full-stack application architecture.
- Persistent application data and user workflows.
- Performance measurement and testing.

## Current Scope

StoryForgeAI is a personal engineering project and is not presented as a general-purpose or production-scale language model. Its benchmark results reflect the tested deployment configuration and workload.

## Author

**Vikas Krishna**

Information Systems student at Stony Brook University.

GitHub: [Vikas-Krishna1](https://github.com/Vikas-Krishna1)

Repository: [StoryForgeAI](https://github.com/Vikas-Krishna1/StoryForgeAI)
