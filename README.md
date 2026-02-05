# Knowledge Graph Playground

An experimental project to build a resume knowledge graph system that ingests resume files into a Neo4j graph database, extracts key entities, and enables intelligent semantic search and Q&A over the data.

## Features

- **Resume Ingestion**: Automatically processes resume files from a directory and builds a knowledge graph
- **Entity Extraction**: Extracts and structures key information including:
  - Names
  - Companies worked for
  - Locations (city, state, country)
  - Contact details (email, phone)
  - Education history
  - Certifications
- **Semantic Search**: Performs hybrid search combining keyword and semantic understanding
- **Q&A Capabilities**: Ask natural language questions about the resumes and get synthesized answers
- **Graph-Based Storage**: Leverages Neo4j for efficient relationship queries and traversals

## Architecture

This project uses:
- **Graphiti Core**: Framework for building knowledge graphs with episodic memory
- **Neo4j**: Graph database for storing entities and relationships
- **Ollama**: Local LLM inference with:
  - `granite4:latest` for text generation and entity extraction
  - `nomic-embed-text` for semantic embeddings
- **Async/Await**: Built with Python asyncio for concurrent processing

## Requirements

- Python >= 3.13
- Neo4j database (local or remote)
- Ollama server running locally
- One of the following package managers:
  - `uv` (recommended)
  - `pip`

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd knowledge_graph
```

### 2. Set up Python environment (using uv)

```bash
# Install uv if you don't have it: pip install uv
uv sync
```

Or using pip:

```bash
pip install -r requirements.txt
```

### 3. Set up Ollama

Install Ollama from [ollama.ai](https://ollama.ai/) and pull the required models:

```bash
ollama pull granite4:latest
ollama pull nomic-embed-text
```

Make sure Ollama is running:

```bash
ollama serve
```

### 4. Set up Neo4j

Install Neo4j and start the database service. The default connection settings are:
- URI: `bolt://localhost:7687`
- User: `neo4j`
- Password: `password` (change this to your actual password)

### 5. Configure environment variables

Create a `.env` file or set the following environment variables:

```bash
export NEO4J_URI="bolt://localhost:7687"
export NEO4J_USER="neo4j"
export NEO4J_PASSWORD="your_password_here"
```

Or modify the defaults directly in `main.py`.

## Usage

### 1. Prepare your resumes

Place your resume files (`.md`, `.txt`, `.pdf`, etc.) in the `resumes/` directory.

```
context_graph/
├── resumes/
│   ├── resume1.txt
│   ├── resume2.txt
│   └── ...
```

### 2. Run the main application

```bash
python main.py
```

You'll be prompted with two options:

1. **Build (or rebuild) the knowledge graph from resumes** - Processes all resumes and creates episodes in the graph
2. **Use existing knowledge graph** - Skips ingestion and jumps to Q&A

### 3. Ask questions

Once the graph is ready, you can ask questions about the resumes:

```
Ask a question: What companies has John worked at?
Ask a question: Who has experience with machine learning?
Ask a question: List all the universities mentioned in the resumes
Ask a question: Which candidates have AWS certifications?
```

Press `Ctrl+C` to exit the Q&A loop.

### 4. Quickstart script

An alternative quickstart script is available at `quickstart_neo4j.py` with additional features. You can modify and run it for specialized use cases.

```bash
python quickstart_neo4j.py
```

## Configuration

### Neo4j Connection

Edit the connection parameters in `main.py`:

```python
neo4j_uri = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
neo4j_user = os.environ.get('NEO4J_USER', 'neo4j')
neo4j_password = os.environ.get('NEO4J_PASSWORD', 'password')
```

### Ollama Configuration

The LLM and embedding models are configured as:

```python
llm_config = LLMConfig(
    api_key="ollama",  # Placeholder, Ollama doesn't require real API key
    model="granite4:latest",
    small_model="granite4:latest",
    base_url="http://localhost:11434/v1",  # Ollama's OpenAI-compatible endpoint
)
```

For embeddings:

```python
OpenAIEmbedderConfig(
    api_key="ollama",
    embedding_model="nomic-embed-text",
    embedding_dim=768,
    base_url="http://localhost:11434/v1",
)
```

## Project Structure

```
context_graph/
├── .gitignore              # Git ignore rules
├── .python-version         # Python version specification
├── README.md               # This file
├── knowledge_graph.py      # Knowledge graph utilities
├── main.py                 # Main application script
├── pyproject.toml          # Project dependencies and metadata
├── quickstart_neo4j.py     # Alternative quickstart script
├── uv.lock                 # Dependency lock file
├── .venv/                  # Python virtual environment
└── resumes/                # Directory for resume files
```

## How It Works

1. **Ingestion Phase**:
   - Reads all files from the `resumes/` directory
   - Uses Ollama to extract key entities (name, companies, locations, etc.)
   - Creates episodes in the knowledge graph for each resume
   - Processes resumes concurrently for faster ingestion

2. **Search Phase**:
   - Takes user queries as input
   - Performs hybrid search (keyword + semantic) using RRF (Reciprocal Rank Fusion)
   - Retrieves relevant facts from the knowledge graph
   - Uses Ollama to synthesize a natural language answer with citations

3. **Graph Structure**:
   - Entities are stored as nodes with types
   - Relationships connect related entities
   - Episodes link all information from a single resume
   - Enables complex queries like "find candidates who worked at X and have certification Y"

## Troubleshooting

### Neo4j Connection Issues

If you see connection errors:
- Verify Neo4j is running: `brew services list` (macOS) or `systemctl status neo4j` (Linux)
- Check your credentials in the environment variables
- Ensure the URI includes the correct port (typically 7687 for Bolt, 7474 for HTTP)

### Ollama Issues

If Ollama doesn't respond:
- Check Ollama is running: `ollama serve`
- Verify models are installed: `ollama list`
- Test the API: `curl http://localhost:11434/api/generate -d '{"model":"granite4:latest","prompt":"test"}'`

### Memory Issues

For large numbers of resumes, consider:
- Processing resumes in batches
- Increasing Neo4j heap size if needed
- Monitoring memory usage during ingestion

## Contributing

Contributions are welcome! Feel free to submit issues or pull requests.

## License

Add your license information here.

## Acknowledgments

- Built with [Graphiti Core](https://github.com/getgrai/graphiti)
- Powered by [Neo4j](https://neo4j.com/)
- Runs on [Ollama](https://ollama.ai/)

## Contact

For questions or issues, please open an issue on the repository.
