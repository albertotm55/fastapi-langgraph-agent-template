from typing import  Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.session import get_session
from app.rag.models import DocumentChunk, BusinessData
from app.rag.embedding_service import get_embedding_service

# Configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
DOC_SOURCE = "Internal Policies Manual"

# Mock Data
MOCK_DOCUMENT_TEXT = """
Section 1: Company Policies and Procedures
The company is committed to maintaining a flexible work environment. Employees are entitled to 20 days of paid vacation per year, accrued monthly. Sick leave must be requested 24 hours in advance, except in emergency situations. Remote work agreements must be formally approved by the department manager and HR, and are subject to review every six months. All employees must complete annual security training.

Section 2: IT Security Guidelines
Passwords must be at least 12 characters long and include a mix of uppercase letters, lowercase letters, numbers, and symbols. Passwords must be changed every 90 days. Do not share credentials under any circumstances. Phishing attempts must be reported immediately to the IT department by forwarding the suspicious email to security@company.com. Laptops must be encrypted and locked when left unattended.

Section 3: Financial Reporting Standards
All expense reports must be submitted within 30 days of the expense date. Receipts are mandatory for all purchases over $50. Travel expenses exceeding $1,000 require pre-approval from the CFO. The fiscal year runs from January 1st to December 31st. Quarterly budget reviews are mandatory for all department heads. The company uses a standardized accounting system.
"""

MOCK_BUSINESS_DATA: list[dict[str, Any]] = [
    {
        "name": "Q3 Revenue Report",
        "category": "Financial",
        "value": 4500000,
        "description": "Total revenue generated in the third quarter of the fiscal year. Excludes foreign exchange adjustments."
    },
    {
        "name": "Annual Employee Count",
        "category": "HR",
        "value": 255,
        "description": "Current total number of full-time and part-time employees as of the last day of Q4."
    },
    {
        "name": "Server Downtime Hours",
        "category": "IT Operations",
        "value": 12,
        "description": "Total unplanned server downtime in hours over the last six months, critical for service level agreements."
    },
    {
        "name": "Marketing Campaign Budget",
        "category": "Marketing",
        "value": 150000,
        "description": "Allocated budget for the upcoming Q1 digital marketing campaign targeting key markets."
    }
]

async def ingest_documents(session: AsyncSession, embedding_service: Any):
    """
    Ingests unstructured text, chunks it, embeds each chunk, and saves it to the database.
    """
    print("--- Starting document ingestion (unstructured text) ---")

    # 1. Initialize text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        is_separator_regex=False,
    )

    # 2. Split text into chunks
    chunks = text_splitter.split_text(MOCK_DOCUMENT_TEXT)
    
    # 3. Generate embeddings and prepare data for saving
    new_chunks_count = 0
    
    
    for i, chunk_content in enumerate(chunks):
        # Generate embedding for the chunk content
        try:
            embedding = embedding_service.embed_query(chunk_content)
        except Exception as e:
            print(f"Error generating embedding for chunk {i}: {e}")
            continue

        # Create a new DocumentChunk instance
        new_chunk = DocumentChunk(
            content=chunk_content,
            source=DOC_SOURCE,
            embedding=embedding.tolist()
        )
        
        # Add to session
        session.add(new_chunk)
        new_chunks_count += 1

    # 4. Commit changes
    await session.commit()
    print(f"✅ Successfully ingested {new_chunks_count} document chunks.")


async def ingest_business_data(session: AsyncSession, embedding_service: Any):
    """
    Ingests structured business data, creates a combined embedding, and saves it.
    """
    print("\n--- Starting business data ingestion (structured data) ---")
    
    new_data_count = 0
    
    for data_item in MOCK_BUSINESS_DATA:
        # Create a text representation of the structured data for embedding
        # This allows a single vector to capture the essence of the item
        text_representation = (
            f"Business Item: {data_item['name']}. "
            f"Category: {data_item['category']}. "
            f"Value: {data_item['value']}. "
            f"Description: {data_item['description']}."
        )

        # Generate embedding for the text representation
        try:
            embedding = embedding_service.embed_query(text_representation)
        except Exception as e:
            print(f"Error generating embedding for data item '{data_item['name']}': {e}")
            continue

        # Create a new BusinessData instance
        new_data = BusinessData(
            name=data_item["name"],
            category=data_item["category"],
            value=data_item["value"],
            description=data_item["description"],
            embedding=embedding.tolist()
        )
        
        # Add to session
        session.add(new_data)
        new_data_count += 1

    # Commit changes
    await session.commit()
    print(f"✅ Successfully ingested {new_data_count} business data items.")

async def main():
    """
    Main function to initialize services and run the ingestion process.
    """
    print("--- Initializing RAG Ingestion Process ---")
    
    # Initialize services
    try:
        embedding_service = get_embedding_service(local=True)
    except Exception as e:
        print(f"FATAL: Failed to initialize embedding service. Ensure MODEL_GGUF_PATH is correct and the model is downloaded. Error: {e}")
        return

    # Use a database session
    async for session in get_session():
        try:
            # 1. Ingest Documents
            await ingest_documents(session, embedding_service)
            
            # 2. Ingest Business Data
            await ingest_business_data(session, embedding_service)

        except Exception as e:
            await session.rollback()
            print(f"An error occurred during ingestion: {e}")
            # Re-raise the exception after rollback to show the error
            raise

        print("\n--- Ingestion Process Complete ---")

if __name__ == '__main__':
    import asyncio
    asyncio.run(main())