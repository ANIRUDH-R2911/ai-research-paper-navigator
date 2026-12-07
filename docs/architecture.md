
# AI Research Paper Navigator – Architecture

**Version:** 0.1  
**Status:** Initial architecture proposal  
**Project:** ChiEAC AI Research Paper Navigator

## 1. Project Overview

The AI Research Paper Navigator is an Agentic AI research assistant designed to help graduate students, researchers, and early-career academics discover, understand, compare, and organize scientific publications.

The application will provide four primary capabilities:

1. Academic paper discovery.
2. Individual research paper analysis and question answering.
3. Multi-paper comparative analysis.
4. Persistent research workspace.

The system will prioritize evidence-grounded responses, traceable page-level citations, modular architecture, and responsible handling of research documents.

## 2. Architectural Approach

The application will follow a **modular monolithic architecture**.

The system will be developed as one deployable application with clearly separated internal modules.

This approach provides:

- Simpler development and deployment.
- Easier debugging and testing.
- Clear separation of responsibilities.
- Lower infrastructure and maintenance costs.
- Flexibility to extract independent services later if justified.

Microservices will not be introduced unless future requirements demonstrate a genuine need.

## 3. High-Level Architecture

The architecture consists of the following layers:

1. Presentation layer – Streamlit interface.
2. Application layer – services and business logic.
3. Agent orchestration layer – LangGraph workflows.
4. LLM layer – LangChain integrations and configurable model providers.
5. Document processing layer – PDF parsing and chunking.
6. Retrieval layer – embeddings, vector search, and evidence retrieval.
7. Academic integration layer – OpenAlex and arXiv.
8. Persistence layer – SQLite and local filesystem.
9. Validation and evaluation layer – Pydantic, automated tests, and evaluation metrics.

### System flow

```text
                  USER
                    |
                    v
             STREAMLIT UI
                    |
                    v
          APPLICATION SERVICES
                    |
                    v
             LANGGRAPH AGENT
                    |
          +---------+----------+
          |         |          |
          v         v          v
      Academic   Paper       Library
      Search     Analysis    Operations
      Tools      Workflow
          |         |
          v         v
      OpenAlex   Document Processing
      arXiv      (Docling)
                    |
                    v
               Chunking
                    |
                    v
              Embeddings
                    |
                    v
                ChromaDB
                    |
                    v
             Evidence Retrieval
                    |
                    v
             LLM Generation
                    |
                    v
          Evidence Validation
                    |
                    v
              USER RESPONSE

       SQLite <----> Application Services
       Local Files <-> PDF and Data Storage
```

This diagram represents the intended logical flow. Individual workflows may bypass components that are not required for a particular operation.

## 4. Component Responsibilities

### 4.1 Presentation Layer

**Technology:** Streamlit

Responsibilities:

- Research paper search interface.
- PDF upload interface.
- Paper question-answering interface.
- Multi-paper comparison interface.
- Research collection management.

The presentation layer will communicate with application services rather than directly implementing business logic.

### 4.2 Academic Search Integration

**Technologies:** OpenAlex API and arXiv API

Responsibilities:

- Search academic publications.
- Retrieve paper metadata.
- Normalize results from different providers.
- Identify legitimate open-access full-text availability.
- Deduplicate publications.

The system will distinguish between publication metadata and actual full-text availability.

It will not bypass paywalls or download papers without legitimate access.

### 4.3 Document Processing

**Technology:** Docling (proposed)

Responsibilities:

- Load uploaded research PDFs.
- Extract document text and structure.
- Identify headings and sections.
- Extract tables where supported.
- Preserve page-level metadata.
- Prepare document content for chunking.

Original PDFs will be stored locally and excluded from Git.

### 4.4 Retrieval Layer

**Technologies:** Sentence Transformers and ChromaDB

Initial embedding baseline:

`sentence-transformers/all-MiniLM-L6-v2`

Responsibilities:

- Generate document embeddings.
- Store and retrieve document chunks.
- Support semantic search.
- Preserve paper, page, and section metadata.
- Experiment with different chunking and retrieval configurations.

Every retrieved chunk should retain enough metadata to identify its original paper and page.

### 4.5 LLM and Agent Orchestration

**Technologies:** LangChain and LangGraph

Responsibilities:

- Interpret user requests.
- Route requests to appropriate application capabilities.
- Execute academic search and retrieval tools.
- Generate evidence-grounded responses.
- Support conditional workflows.
- Validate outputs before presenting them.

The initial design will use one manageable agent with multiple workflows rather than an unnecessary multi-agent architecture.

### 4.6 LLM Provider Abstraction

Two inference approaches will be evaluated:

**Local inference**
- Ollama.
- Qwen3 4B as the initial candidate.
- Qwen3 1.7B as a fallback.

**Cloud inference**
- Gemini Flash-Lite.

The final choice will be based on measured latency, tool-calling reliability, output quality, context handling, privacy, and cost.

The application should support provider configuration without requiring changes throughout the business logic.

### 4.7 Persistence Layer

**Technologies:** SQLite and local filesystem

SQLite responsibilities:

- Paper metadata.
- Research collections.
- Saved paper references.
- Workspace organization.
- Relevant application records.

Local filesystem responsibilities:

- Uploaded PDFs.
- Original document files.
- Local application data.

ChromaDB will separately manage vector embeddings and document retrieval data.

The application must maintain consistency between paper records, original files, and associated vector records when papers are removed.

## 5. Core Application Workflows

### 5.1 Academic Paper Discovery

1. User submits a research query.
2. Application interprets the search request.
3. Appropriate academic search tools are invoked.
4. Results are normalized into a common metadata structure.
5. Duplicate publications are identified.
6. Full-text availability is checked where possible.
7. Results are presented to the user.
8. Selected publications can be saved to the research workspace.

### 5.2 Individual Paper Analysis

1. User uploads a research PDF.
2. Document processing extracts text and structure.
3. Content is divided into chunks.
4. Page and section metadata are preserved.
5. Embeddings are generated and indexed.
6. User submits a question.
7. Relevant evidence is retrieved.
8. The LLM generates an answer grounded in retrieved passages.
9. Supporting page citations are validated.
10. The answer and evidence are presented.

If sufficient evidence cannot be retrieved, the application must communicate that limitation rather than invent an answer.

### 5.3 Multi-Paper Comparative Analysis

1. User selects between two and five papers.
2. Relevant evidence is retrieved independently from each paper.
3. Research objectives, methodologies, datasets, metrics, results, and limitations are identified.
4. Evidence from the selected papers is compared.
5. A structured comparison is generated.
6. Supporting citations are validated.
7. Missing or unavailable information is explicitly identified.

### 5.4 Research Workspace

1. User creates a research collection.
2. Publications can be saved or uploaded.
3. Paper metadata and local file references are persisted.
4. Previously saved papers can be revisited.
5. Papers can be selected for comparative analysis.
6. Removal operations clean up associated records and local data.

## 6. Evidence and Citation Strategy

Evidence traceability is a central architectural requirement.

Each document chunk should preserve:

- Paper ID.
- Page number.
- Section name.
- Chunk ID.
- Source document reference.
- Relevant source metadata.

Answers should be grounded in retrieved document evidence.

Citation validation must check that:

- The referenced paper exists.
- The cited page belongs to that paper.
- The evidence actually supports the associated claim.
- Missing evidence is not represented as a verified finding.

The system must never fabricate research findings, page references, or citations.

## 7. Data Management

The initial research corpus will target approximately 30–50 legitimately accessible research papers.

The application will distinguish between:

- Publication metadata.
- Open-access full-text links.
- Locally uploaded PDFs.
- Processed document content.
- Vector embeddings.
- User-created research collections.

Original PDFs, local databases, vector indexes, and model files will remain outside version control unless redistribution is explicitly permitted.

## 8. Validation and Evaluation

**Technologies under consideration:**

- Pydantic – data and output validation.
- Pytest – automated testing.
- Ruff – linting and formatting.
- Ragas – retrieval and answer evaluation.
- LangSmith – workflow tracing and debugging.

Evaluation will consider:

- Academic search relevance.
- Metadata normalization and deduplication.
- Document parsing quality.
- Chunking effectiveness.
- Retrieval precision and recall.
- Answer faithfulness.
- Answer relevance.
- Citation correctness.
- Latency and reliability.

Manually verified evaluation examples will be maintained alongside automated evaluation.

LLM-as-judge metrics will not be treated as the sole measure of correctness.

## 9. Security and Privacy

The application will follow these principles:

- Store API keys in environment variables.
- Never commit `.env` or credentials.
- Exclude research PDFs and local databases from Git.
- Validate uploaded files.
- Handle unsupported and malformed PDFs safely.
- Avoid exposing sensitive document content through external tracing.
- Apply appropriate input and output validation.
- Use HTTPS for public deployment.
- Evaluate authentication and access controls before production deployment.

## 10. Deployment Strategy

The deployment approach is not finalized.

Hosting options will be evaluated based on:

- HTTPS support.
- Custom domain support.
- Persistent storage.
- Memory and CPU requirements.
- Application availability.
- Security.
- Maintenance requirements.
- Recurring costs.

The target is a stable, publicly accessible application with a secure custom domain where feasible.

No paid hosting or domain commitment will be made without reviewing the cost first.

## 11. Proposed Technology Stack

| Layer | Technology |
|---|---|
| Programming | Python 3.12 |
| UI | Streamlit |
| LLM framework | LangChain |
| Agent orchestration | LangGraph |
| Local inference | Ollama |
| Cloud inference | Gemini Flash-Lite |
| Academic search | OpenAlex, arXiv |
| PDF processing | Docling |
| Embeddings | Sentence Transformers |
| Vector database | ChromaDB |
| Application database | SQLite |
| Validation | Pydantic |
| Tool interoperability | Native tool calling, MCP |
| Observability | LangSmith |
| Evaluation | Ragas |
| Testing | Pytest |
| Code quality | Ruff |
| Version control | Git and GitHub |

Technologies are subject to implementation requirements and evaluation. Not every proposed framework must be included if it does not provide meaningful value.

## 12. Known Architectural Decisions Pending Validation

The following decisions will be revisited during implementation:

1. Local versus cloud LLM inference.
2. PDF parsing quality and page metadata preservation.
3. Chunking strategy and optimal chunk sizes.
4. Embedding and retrieval performance.
5. Need for additional hybrid retrieval techniques.
6. Appropriate use of MCP.
7. Whether Guardrails AI provides value beyond Pydantic and custom validation.
8. Production hosting and persistent storage strategy.

The architecture will evolve based on implementation results and measurable evaluation rather than assumptions.
