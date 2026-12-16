# LocalRag

A small, local-only retrieval-augmented generation prototype. It reads `.txt`
and `.md` files, stores chunks and vectors in SQL Server 2025 LocalDB, retrieves
relevant chunks with cosine distance, and asks Ollama to answer from those
chunks. It does not use Docker or a separate vector database.

## Requirements

- .NET 10 SDK or newer
- SQL Server 2025 LocalDB
- Ollama running at `http://localhost:11434`
- The chat model configured in `appsettings.json` (default: `gemma4:e2b`)
- An embedding model configured in `appsettings.json` (default: `embeddinggemma`)

Pull the embedding model once if it is not already installed:

```powershell
ollama pull embeddinggemma
```

The chat and embedding models are separate. Use the same embedding model for
both indexing documents and embedding questions. If you change the embedding
model or its dimensions after indexing, use a fresh database and re-index the
documents so vectors from different models are not mixed.

## Run it

From the project directory:

```powershell
dotnet restore
dotnet run -- init
dotnet run -- ingest .\sample_data
dotnet run -- ask "What is the return period?"
```

`init` creates the LocalDB database and tables. Ingestion searches the folder
and its subfolders for `.txt` and `.md` files. The app preserves each file path
and chunk number so answers can show their sources.

Run the automated tests with:

```powershell
dotnet test .\tests\LocalRag.Tests\LocalRag.Tests.csproj
```

The included sample files describe a fictional product return policy. Try:

```powershell
dotnet run -- ask "How many days do customers have to return a product?"
```

## Configuration

Edit `appsettings.json` to adjust the LocalDB connection, Ollama models,
embedding dimension, chunk size/overlap, embedding batch size, or number of
retrieved chunks. The equivalent `LOCALRAG_*` environment variables override
settings for the current process.

SQL Server 2025 exact vector search is used for this first small corpus. The app
does not depend on SQL Server's preview vector-index feature.

## Phase 1 boundaries

- Supported input formats: plain text (`.txt`) and Markdown (`.md`).
- Interface: console commands only.
- LocalDB is intended for a local single-user prototype. A later server
  deployment should use a full SQL Server instance.
- PDF, Word, and Excel extraction are future phases.
