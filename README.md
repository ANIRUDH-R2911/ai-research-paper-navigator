
# AI Research Paper Navigator

An Agentic AI assistant for discovering, understanding, comparing, and organizing scientific research papers.

## Overview

The goal is to simplify research workflows for graduate students, researchers, and early-career academics by combining academic search, document intelligence, retrieval-augmented generation, and agentic AI workflows.

## Planned Features

- **Academic Paper Discovery:** Search scientific publications using OpenAlex and arXiv.
- **Individual Paper Analysis:** Upload research PDFs, generate summaries, and ask questions about their contents.
- **Evidence-Grounded Question Answering:** Retrieve relevant passages and provide page-level citations.
- **Comparative Analysis:** Compare 2–5 research papers across methodologies, datasets, metrics, findings, and limitations.
- **Research Workspace:** Save papers, organize research collections, and revisit previous analyses.

> Note: These are planned capabilities. Features will be marked as implemented as development progresses.

## Technology Stack

| Component | Technology |
|---|---|
| Programming | Python 3.12 |
| User Interface | Streamlit |
| LLM Framework | LangChain |
| Agent Orchestration | LangGraph |
| Local LLM | Ollama |
| Cloud LLM | Gemini Flash-Lite |
| Academic Search | OpenAlex, arXiv |
| PDF Processing | Docling |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Application Database | SQLite |
| Data Validation | Pydantic |
| Tool Interoperability | Native Tool Calling, MCP |
| Observability | LangSmith |
| Evaluation | Ragas |
| Testing | Pytest |
| Code Quality | Ruff |

The final technology choices will be guided by implementation requirements and evaluation.

## Architecture

The application follows a modular monolithic architecture with the following logical layers:

1. Presentation
2. Application Services
3. Agent Orchestration
4. LLM Integration
5. Document Processing
6. Retrieval
7. Academic API Integrations
8. Persistence
9. Validation and Evaluation

See [Architecture Documentation](docs/architecture.md) for further details.

## Project Structure

```text
ai-research-paper-navigator/
├── app/                  # Streamlit application
├── src/
│   ├── agents/           # Agent orchestration
│   ├── academic_search/  # Academic search integrations
│   ├── document_processing/
│   ├── retrieval/
│   ├── llm/
│   ├── services/
│   ├── database/
│   ├── schemas/
│   └── tools/
├── mcp_server/
├── evaluation/
├── tests/
├── data/
├── docs/
├── requirements.in
├── requirements.txt
├── pyproject.toml
└── README.md
```

## Local Development Setup

### Prerequisites

- Python 3.12
- Git
- Windows, macOS, or Linux

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/ai-research-paper-navigator.git
cd ai-research-paper-navigator
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

### 4. Configure environment variables

Copy the example configuration:

```powershell
Copy-Item .env.example .env
```

Add API credentials when required.

Never commit your `.env` file or expose API keys.

## Development Status

**Current milestone:** Project foundation and architecture setup.

| Milestone | Status |
|---|---|
| Project structure | Completed |
| Development environment | Completed |
| Dependency configuration | Completed |
| Initial architecture | Completed |
| Pydantic schemas | Planned |
| Academic paper discovery | Planned |
| PDF ingestion and processing | Planned |
| Retrieval and question answering | Planned |
| Agentic workflows | Planned |
| Comparative analysis | Planned |
| Evaluation and deployment | Planned |

## Engineering Principles

- Evidence-grounded responses.
- Verifiable page-level citations.
- No fabricated research findings.
- Responsible handling of research documents.
- Modular and testable application logic.
- Evaluation-driven technical decisions.
- Preference for free and open-source technologies.

## Deployment

Production hosting and custom domain configuration are planned. Hosting decisions will consider HTTPS, persistent storage, security, performance, and recurring costs.

## Community

Developed as a community-oriented project for ChiEAC to make scientific literature more accessible and easier to navigate.

## License

License to be determined.
