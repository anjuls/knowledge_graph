import asyncio
import os
import sys
import glob
import httpx
from datetime import datetime, timezone

from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF

from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

# Neo4j connection parameters (edit as needed or set via environment variables)
neo4j_uri = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
neo4j_user = os.environ.get('NEO4J_USER', 'neo4j')
neo4j_password = os.environ.get('NEO4J_PASSWORD', 'password')

if not neo4j_uri or not neo4j_user or not neo4j_password:
    raise ValueError('NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD must be set')

# LLM and embedding configuration for Ollama + Granite4 + Nomic
llm_config = LLMConfig(
    api_key="ollama",  # Ollama doesn't require a real API key, but some placeholder is needed
    model="granite4:latest",
    small_model="granite4:latest",
    base_url="http://localhost:11434/v1",  # Ollama's OpenAI-compatible endpoint
)

async def process_resume(graphiti, resume_path, i):
    try:
        with open(resume_path, "r", encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        print(f"Failed to read {resume_path}: {e}")
        return

    # Extract key entities from the resume for logging purposes only
    print(f"Extracting entities from {os.path.basename(resume_path)}...")
    entities = await extract_key_entities(content)

    if entities:
        print(f"  Extracted: Name={entities.get('name')}, Companies={len(entities.get('companies', []))}, " +
              f"Locations={len(entities.get('locations', []))}, Education={len(entities.get('education', []))}, " +
              f"Certificates={len(entities.get('certificates', []))}")
    else:
        print(f"  No entities found in {os.path.basename(resume_path)}")

    episode = {
        'content': content,
        'type': EpisodeType.text,
        'description': f'Resume file: {os.path.basename(resume_path)}',
    }

    await graphiti.add_episode(
        name=f'resume_{i}',
        episode_body=episode['content'],
        source=episode['type'],
        source_description=episode['description'],
        reference_time=datetime.now(timezone.utc),
    )
    print(f"Added resume to knowledge graph: {resume_path}")

async def extract_key_entities(content: str) -> dict:
    """Extract key entities from resume content using Ollama."""
    prompt = f"""Extract the following entities from this resume and return as JSON:
- name: person's full name
- companies: list of companies worked for
- locations: list of locations mentioned (city, state, country)
- contact_details: email and phone number
- education: list of colleges/schools attended
- certificates: list of certifications achieved

Resume content:
{content}

Return JSON in this exact format:
{{"name": "", "companies": [], "locations": [], "contact_details": {{}}, "education": [], "certificates": []}}"""

    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "granite4:latest",
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=60.0,
            )
            response.raise_for_status()
            result = response.json()
            json_str = result.get("response", "").strip()

            # Parse JSON from the response
            import json
            # Clean up the response to extract JSON
            lines = json_str.split('\n')
            json_text = None
            for line in lines:
                if '{' in line and '}' in line:
                    # Find the complete JSON object
                    start = line.find('{')
                    if start != -1:
                        # Look for matching closing brace
                        brace_count = 0
                        for idx, char in enumerate(line[start:], start):
                            if char == '{':
                                brace_count += 1
                            elif char == '}':
                                brace_count -= 1
                                if brace_count == 0:
                                    json_text = line[start:idx+1]
                                    break
                        if json_text:
                            break

            if json_text:
                entities = json.loads(json_text)
                return entities
            return {}
    except Exception as e:
        print(f"Error extracting entities: {e}")
        return {}

async def build_knowledge_graph_from_resumes(resume_dir):
    # Gather all resume files (supports .md, .txt, .pdf, etc. as needed)
    resume_files = glob.glob(os.path.join(resume_dir, "*"))
    if not resume_files:
        print(f"No resumes found in {resume_dir}")
        return None

    llm_client = OpenAIGenericClient(config=llm_config)
    graphiti = Graphiti(
        neo4j_uri, neo4j_user, neo4j_password,
        llm_client=llm_client,
        embedder=OpenAIEmbedder(
            config=OpenAIEmbedderConfig(
                api_key="ollama",
                embedding_model="nomic-embed-text",
                embedding_dim=768,
                base_url="http://localhost:11434/v1",
            )
        ),
        cross_encoder=OpenAIRerankerClient(client=llm_client, config=llm_config),
    )

    try:
        # Launch tasks in parallel for faster ingestion
        tasks = [
            process_resume(graphiti, resume_path, i)
            for i, resume_path in enumerate(resume_files)
        ]
        await asyncio.gather(*tasks)

        print("\nKnowledge graph creation complete.")
        return graphiti

    except Exception as e:
        print(f"Error during knowledge graph creation: {e}")
        return None

async def generate_answer_with_ollama(prompt: str) -> str:
    """Generate an answer using Ollama API directly."""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "granite4:latest",
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=60.0,
            )
            response.raise_for_status()
            result = response.json()
            return result.get("response", "").strip()
    except Exception as e:
        print(f"Error generating response from Ollama: {e}")
        return None

async def qa_loop(graphiti):
    print("\nYou can now ask questions about the resumes in the knowledge graph.")
    print("The graph includes entities: Name, Companies, Locations, Contact Details, Education, and Certificates.")
    print("Press Ctrl+C to exit.\n")
    try:
        while True:
            query = input("Ask a question: ").strip()
            if not query:
                continue

            print(f"\nSearching for: '{query}'")
            results = await graphiti.search(query)

            if not results:
                print("No results found.")
                continue

            # Collect facts for LLM synthesis
            facts = [result.fact for result in results if hasattr(result, "fact")]
            citations = [result.uuid for result in results if hasattr(result, "uuid")]

            if not facts:
                print("No facts extracted from search results.")
                continue

            # Use the LLM to paraphrase/summarize the answer
            llm_prompt = (
                f"Given the following facts from resumes, answer the question: '{query}'. "
                "Provide a concise, natural language answer.\n\n"
                "Facts:\n" + "\n".join(f"- {fact}" for fact in facts) +
                f"\n\nQuestion: {query}\nAnswer:"
            )

            # Generate answer using Ollama API
            answer = await generate_answer_with_ollama(llm_prompt)

            if not answer:
                print("Failed to generate an answer.")
                continue

            citation_str = ", ".join(citations) if citations else "N/A"
            print(f"\nAnswer: {answer}")
            if citations:
                print(f"Citations: {citation_str}")

    except KeyboardInterrupt:
        print("\nExiting QA loop.")

async def main():
    resume_dir = os.path.join(os.path.dirname(__file__), "resumes")

    print("Choose an option:")
    print("1. Build (or rebuild) the knowledge graph from resumes")
    print("2. Use existing knowledge graph (skip resume ingestion)")
    choice = input("Enter 1 or 2: ").strip()

    llm_client = OpenAIGenericClient(config=llm_config)
    graphiti = Graphiti(
        neo4j_uri, neo4j_user, neo4j_password,
        llm_client=llm_client,
        embedder=OpenAIEmbedder(
            config=OpenAIEmbedderConfig(
                api_key="ollama",
                embedding_model="nomic-embed-text",
                embedding_dim=768,
                base_url="http://localhost:11434/v1",
            )
        ),
        cross_encoder=OpenAIRerankerClient(client=llm_client, config=llm_config),
    )

    if choice == "1":
        await build_knowledge_graph_from_resumes(resume_dir)
        print("Knowledge graph built/refreshed.")

    # If choice is 2 or after building, continue to QA loop
    await qa_loop(graphiti)
    await graphiti.close()
    print("Connection to Neo4j closed.")

if __name__ == "__main__":
    asyncio.run(main())
