"""
Copyright 2025, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from logging import INFO

from dotenv import load_dotenv

from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_config_recipes import NODE_HYBRID_SEARCH_RRF

from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient

# Configure Ollama LLM client
llm_config = LLMConfig(
    api_key="ollama",  # Ollama doesn't require a real API key, but some placeholder is needed
    model="granite4:latest",
    small_model="granite4:latest",
    base_url="http://localhost:11434/v1",  # Ollama's OpenAI-compatible endpoint
)

#################################################
# CONFIGURATION
#################################################
# Set up logging and environment variables for
# connecting to Neo4j database
#################################################

# Configure logging
logging.basicConfig(
    level=INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger(__name__)

load_dotenv()

# Neo4j connection parameters
# Make sure Neo4j Desktop is running with a local DBMS started
neo4j_uri = os.environ.get('NEO4J_URI', 'bolt://localhost:7687')
neo4j_user = os.environ.get('NEO4J_USER', 'neo4j')
neo4j_password = os.environ.get('NEO4J_PASSWORD', 'password')

if not neo4j_uri or not neo4j_user or not neo4j_password:
    raise ValueError('NEO4J_URI, NEO4J_USER, and NEO4J_PASSWORD must be set')


async def main():
    #################################################
    # INITIALIZATION
    #################################################
    # Connect to Neo4j and set up Graphiti indices
    # This is required before using other Graphiti
    # functionality
    #################################################

    llm_client = OpenAIGenericClient(config=llm_config)

    # Initialize Graphiti with Neo4j connection
    graphiti = Graphiti(neo4j_uri, neo4j_user, neo4j_password,
        llm_client=llm_client,
           embedder=OpenAIEmbedder(
               config=OpenAIEmbedderConfig(
                   api_key="ollama",  # Placeholder API key
                   embedding_model="nomic-embed-text",
                   embedding_dim=768,
                   base_url="http://localhost:11434/v1",
               )
           ),
           cross_encoder=OpenAIRerankerClient(client=llm_client, config=llm_config),
    )

    try:
        #################################################
        # ADDING EPISODES
        #################################################
        # Episodes are the primary units of information
        # in Graphiti. They can be text or structured JSON
        # and are automatically processed to extract entities
        # and relationships.
        #################################################

        # Example: Add Episodes
        # Episodes list containing both text and JSON episodes
        episodes = [
            {
                'content': '''
                # Sumedha Rudra

                # 📍Durgapur, West Bengal, India, 713213 |📱 +91-7908050616 | ✉ sumedharudra25@gmail.com |Linkedin : Sumedha Rudra

                #### HR professional with 4.7 years of total experience, including 3.3 years in HR operations, employee engagement, and

                #### end-to-end HR lifecycle management, combining strong people management with process optimization skills.

                ## Experience

                ## CloudRaft, Remote — Associate HR Generalist

                July 2024 - September 2025
                ● **HR Administration:** Created and maintained HR policies (Leave, Remote Work, Grievance, POSH, etc.) and Process documents for
                performance, payroll, and grievance handling. Managed all employee documentation—letters, contracts, NDAs, feedback forms,
                and handbooks—ensuring accuracy and compliance.
                ● **Recruitment & Employee Life cycle:** Managed end-to-end recruitment for IT & non-IT roles, handling sourcing to onboarding.
                Oversaw the complete employee life cycle from hiring to exit, ensuring compliance and a positive experience.
                ● **Employee Engagement** : Led engagement and L&D initiatives including Fun Thursdays, HR Connects, tech sessions, mentorships,
                and recognition programs. Conducted surveys and wellness drives to strengthen culture and morale.
                ● **HR Operations and Administration:** Managed daily HR processes—records, payroll inputs, attendance, and compliance
                coordination—ensuring operational accuracy and efficiency.
                ● **Employee Relations:** Fostered a positive work environment by addressing employee concerns, mediating conflicts, and advising
                on disciplinary actions. Strengthened trust and transparency through clear communication channels and fair workplace practices.
                ● **Strategic Partnership:** Partnered with leadership on workforce planning, audits, and policy alignment to improve HR governance
                and business outcomes.
                ● **Vendor Management:** Managed end-to-end recruitment, IT, payroll, and compliance vendors for quality service, cost efficiency,
                and timely delivery.
                ● **Leadership and Communication** : Mentored HR staff and built strong communication channels across teams, supporting
                collaboration and performance.

                ## CodeCaste Pvt Ltd, Remote — HR Executive

                September 2022 - June 2024
                ● **Hiring Process:** Oversee job postings, candidate screening, interviews, offers, and ensure seamless onboarding.
                ● **Attendance Management:** Monitor and maintain employee attendance records.
                ● **Team Management:** Mentor and support freshers and intern HR team members.
                ● **Recruitment** : Collaborate to identify and hire experienced professionals.
                ● **Communication:** Send regular emails for birthdays, festivals, and events.
                ● **Succession Planning:** Develop and implement succession plans for HR roles.
                ● **Employee Feedback:** Administer monthly feedback forms to improve the work environment.
                ● **Grievance Handling:** Address employee grievances and queries professionally.
                ● **Social Media Management:** Manage the company's social media to promote employer brand.
                ● **Client Relations:** Build and maintain relationships with recruitment clients.

                ## Innowrap Technologies, Remote — Talent Acquisition Intern

                July 2022 - September 2022
                ● Develop and maintain strong relationships with multiple vendors and IT partners to ensure access to top-quality candidates.
                ● Act as a liaison between vendors and internal teams, facilitating seamless communication and collaboration.
                ● Analyze and interpret client requirements, taking proactive measures to meet and exceed their expectations.
                ● Negotiate contracts and budgets with key vendors, ensuring cost efficiency and timely delivery of services aligned with client
                goals.
                ● Expand the vendor network by identifying, onboarding, and managing new partners to enhance recruitment capabilities.
                ● Ensure timely achievement of both short-term and long-term client objectives, meeting all established deadlines.


                ## Byju’s (Think & Learn App), Remote — Student’s Success Specialist (Customer service role)

                July 2021 - April 2022
                ● Mentored and guided students throughout their academic journey, ensuring continuous engagement with learning content and
                tools.
                ● Communicated with students and parents via calls, chats, and video sessions to address queries and provide personalized
                support.
                ● Monitored student performance dashboards to track progress and share regular reports with stakeholders.
                ● Motivated students to achieve academic goals through counseling, performance feedback, and motivation sessions.
                ● Achieved and exceeded weekly and monthly performance targets under managerial guidance.

                ### Skills & Tools

                ##### HR Operations & Administration, Employee Life Cycle Management, Recruitment & Onboarding, Employee Engagement &

                ##### Relations, Policy Development & Compliance, Performance Management Support, Payroll & Vendor Management, Workforce

                ##### Planning & Process Improvement, HR Documentation & Reporting, Communication & Stakeholder Management, Time

                #### Management & Adaptability

                ##### HR & Recruitment Tools: GEM (ATS), LinkedIn, Indeed, Naukri, Wellfound, Hirect, Hirist, Xpayroll

                ##### Project & Task Management: JIRA, Confluence, ClickUp, Trello, Clockify

                ##### Communication & Collaboration: Slack, Microsoft Teams, Skype, Google Workspace, Microsoft 365

                ##### Documentation & Workflow Management: BoxSign, Salesforce

                ##### AI & Productivity Tools: ChatGPT, Gemini

                ### Education

                **-** **_Post Graduation Diploma - Executive HR Management_** — Mizoram University **_|_** **2022-
                -** **_Master of Science - Food & Nutrition_** **—** Seacom Skills University **_|_** **2019-
                -** **_Bachelor of Science - Food & Nutrition_** **—** Asansol Girl’s College | **2016-**

                ### Certifications & Achievements

                - **Certificate in Information Technology (CITA)** – Durgapur Youth Computer Centre | _2021_
                - **Gold Medalist** – Secured _First Class First_ in Master’s Degree


                ''',
                'type': EpisodeType.text,
                'description': 'resume transcript',
            },
        ]

        # Add episodes to the graph
        for i, episode in enumerate(episodes):
            await graphiti.add_episode(
                name=f'resume {i}',
                episode_body=episode['content']
                if isinstance(episode['content'], str)
                else json.dumps(episode['content']),
                source=episode['type'],
                source_description=episode['description'],
                reference_time=datetime.now(timezone.utc),
            )
            print(f'Added episode: Resume  {i} ({episode["type"].value})')

        #################################################
        # BASIC SEARCH
        #################################################
        # The simplest way to retrieve relationships (edges)
        # from Graphiti is using the search method, which
        # performs a hybrid search combining semantic
        # similarity and BM25 text retrieval.
        #################################################

        # Perform a hybrid search combining semantic similarity and BM25 retrieval
        print("\nSearching for: 'Where did Sumedha worked so far?'")
        results = await graphiti.search('Where did Sumedha worked so far?')

        # Print search results
        print('\nSearch Results:')
        for result in results:
            print(f'UUID: {result.uuid}')
            print(f'Fact: {result.fact}')
            if hasattr(result, 'valid_at') and result.valid_at:
                print(f'Valid from: {result.valid_at}')
            if hasattr(result, 'invalid_at') and result.invalid_at:
                print(f'Valid until: {result.invalid_at}')
            print('---')

        #################################################
        # CENTER NODE SEARCH
        #################################################
        # For more contextually relevant results, you can
        # use a center node to rerank search results based
        # on their graph distance to a specific node
        #################################################

        # Use the top search result's UUID as the center node for reranking
        if results and len(results) > 0:
            # Get the source node UUID from the top result
            center_node_uuid = results[0].source_node_uuid

            print('\nReranking search results based on graph distance:')
            print(f'Using center node UUID: {center_node_uuid}')

            reranked_results = await graphiti.search(
                'Where did Sumedha worked so far?', center_node_uuid=center_node_uuid
            )

            # Print reranked search results
            print('\nReranked Search Results:')
            for result in reranked_results:
                print(f'UUID: {result.uuid}')
                print(f'Fact: {result.fact}')
                if hasattr(result, 'valid_at') and result.valid_at:
                    print(f'Valid from: {result.valid_at}')
                if hasattr(result, 'invalid_at') and result.invalid_at:
                    print(f'Valid until: {result.invalid_at}')
                print('---')
        else:
            print('No results found in the initial search to use as center node.')

        #################################################
        # NODE SEARCH USING SEARCH RECIPES
        #################################################
        # Graphiti provides predefined search recipes
        # optimized for different search scenarios.
        # Here we use NODE_HYBRID_SEARCH_RRF for retrieving
        # nodes directly instead of edges.
        #################################################

        # Example: Perform a node search using _search method with standard recipes
        print(
            '\nPerforming node search using _search method with standard recipe NODE_HYBRID_SEARCH_RRF:'
        )

        # Use a predefined search configuration recipe and modify its limit
        node_search_config = NODE_HYBRID_SEARCH_RRF.model_copy(deep=True)
        node_search_config.limit = 5  # Limit to 5 results

        # Execute the node search
        node_search_results = await graphiti._search(
            query='California Governor',
            config=node_search_config,
        )

        # Print node search results
        print('\nNode Search Results:')
        for node in node_search_results.nodes:
            print(f'Node UUID: {node.uuid}')
            print(f'Node Name: {node.name}')
            node_summary = node.summary[:100] + '...' if len(node.summary) > 100 else node.summary
            print(f'Content Summary: {node_summary}')
            print(f'Node Labels: {", ".join(node.labels)}')
            print(f'Created At: {node.created_at}')
            if hasattr(node, 'attributes') and node.attributes:
                print('Attributes:')
                for key, value in node.attributes.items():
                    print(f'  {key}: {value}')
            print('---')

    finally:
        #################################################
        # CLEANUP
        #################################################
        # Always close the connection to Neo4j when
        # finished to properly release resources
        #################################################

        # Close the connection
        await graphiti.close()
        print('\nConnection closed')


if __name__ == '__main__':
    asyncio.run(main())
