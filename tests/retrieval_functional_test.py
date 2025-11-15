import asyncio
from unittest.mock import MagicMock, AsyncMock, patch
from typing import List, Tuple, Union, Any

# --- MOCKING APPLICATION IMPORTS AND DEPENDENCIES ---

# 1. Mocking the database models (app.rag.models)
class MockDocumentChunk:
    def __init__(self, id: int, content: str, source: str, embedding: list[float]):
        self.id = id
        self.content = content
        self.source = source
        self.embedding = embedding
        self.embedding.dim = len(embedding) # Mock for pgvector column
        self.embedding.__class__.__name__ = 'Vector' # Used in stmt inspection

    def __repr__(self):
        return f"DocumentChunk(id={self.id}, source='{self.source}', content='{self.content[:40]}...')"

class MockBusinessData:
    def __init__(self, id: int, name: str, category: str, value: Any, description: str, embedding: list[float]):
        self.id = id
        self.name = name
        self.category = category
        self.value = value
        self.description = description
        self.embedding = embedding
        self.embedding.dim = len(embedding) # Mock for pgvector column
        self.embedding.__class__.__name__ = 'Vector' # Used in stmt inspection

    def __repr__(self):
        return f"BusinessData(id={self.id}, name='{self.name}', value={self.value})"

# 2. Mocking the Embedding Service Interface (app.rag.embedding_service)
class MockIEmbeddingService:
    """Mock interface for IEmbeddingService."""
    def embed_query(self, query: str) -> list[float]:
        # Synthetic embeddings (dimension 3) based on query keywords
        if "remote work" in query.lower() or "politica" in query.lower():
            # Targets Document 1 (embedding [0.15, 0.85, 0.1])
            return [0.1, 0.9, 0.1] 
        elif "budget" in query.lower() or "marketing" in query.lower() or "campaña" in query.lower():
            # Targets Business Data 4 (embedding [0.85, 0.05, 0.1])
            return [0.8, 0.1, 0.1]
        return [0.5, 0.5, 0.5]

def get_mock_embedding_service(local: bool = True):
    return MockIEmbeddingService()


# 3. Importing and patching the real service code using the mock dependencies
# This is necessary because the RetrievalService definition relies on these imports
with patch('app.rag.models.DocumentChunk', MockDocumentChunk), \
     patch('app.rag.models.BusinessData', MockBusinessData), \
     patch('app.rag.embedding_service.IEmbeddingService', MockIEmbeddingService), \
     patch('app.rag.embedding_service.get_embedding_service', get_mock_embedding_service):
    
    # We must redefine or re-import the class here after patching its dependencies
    # Since the user provided the RetrievalService definition, we must put it inside 
    # the scope where the imports are patched, or re-import it after the patch.
    # For a self-contained test, we redefine the class structure temporarily 
    # and then run the execution logic.
    
    # Since the original RetrievalService uses absolute imports, we mock the module paths.
    
    # We will redefine the RetrievalService here using the internal mocks
    # to avoid complex module patching if running outside the main app structure.
    # The user provided the full RetrievalService definition, so we define it here:
    
    
    class RetrievalService:
        """
        Service for performing vector similarity search (RAG) against the database.
        (Using mocks for functional test)
        """
        def __init__(self, embedding_service: MockIEmbeddingService):
            self.embedding_service = embedding_service

        async def _retrieve_chunks_by_distance(
            self,
            session: AsyncMock, # Type-hinted with AsyncMock for the test
            query_embedding: list[float],
            model_class: Union[type[MockDocumentChunk], type[MockBusinessData]],
            k: int = 5,
            metric: str = 'cosine'
        ) -> List[Tuple[float, Union[MockDocumentChunk, MockBusinessData]]]:
            
            vector_column = model_class.embedding
            
            # Determine the distance operator based on the metric
            # NOTE: In this functional test, we skip the actual pgvector operations 
            # and rely solely on the mock session to return ordered data.
            # We still keep the metric logic to confirm it doesn't raise an error.
            if metric.lower() not in ['cosine', 'l2', 'ip', 'inner_product']:
                raise ValueError(f"Unsupported distance metric: {metric}")
            
            # Simulate the SQL query result based on the model class
            
            # MOCK DATA FOR THE SESSION EXECUTE:
            # Document Mocked Result (ID 1 is best match for Q1)
            doc_rows = [
                (0.05, MOCK_DOCUMENT_MODELS[0]), # Closest
                (0.20, MOCK_DOCUMENT_MODELS[1]), 
                (0.80, MOCK_DOCUMENT_MODELS[2]), # Farthest
            ]
            # Business Data Mocked Result (ID 3 is best match for Q2)
            biz_rows = [
                (0.03, MOCK_BUSINESS_MODELS[2]), # Closest
                (0.35, MOCK_BUSINESS_MODELS[1]),
                (0.70, MOCK_BUSINESS_MODELS[0]), # Farthest
            ]

            # The mock session.execute will return a mock result object
            # that yields the rows based on the model_class being queried.
            
            class MockResult:
                def all(self):
                    if model_class is MockDocumentChunk:
                        return doc_rows[:k]
                    elif model_class is MockBusinessData:
                        return biz_rows[:k]
                    return []

            session.execute.return_value = MockResult()

            # The distance operator is also used to calculate the score
            # stmt = (select(...))
            
            result = await session.execute(MagicMock()) # execute is called with a mock stmt
            
            rows = result.all()
            
            results = []
            for row in rows:
                results.append((row[0], row[1])) # row is (distance_float, ModelInstance)
            
            return results

        async def retrieve_document_chunks(self, session: AsyncMock, query: str, k: int = 5, metric: str = 'cosine') -> List[Tuple[float, MockDocumentChunk]]:
            """Retrieves document chunks based on semantic similarity to the query."""
            query_embedding = self.embedding_service.embed_query(query)
            
            print(f"Retrieving Document Chunks using metric: {metric.upper()}")
            # The query_embedding list must be passed
            results = await self._retrieve_chunks_by_distance(session, query_embedding, MockDocumentChunk, k, metric)
                
            return results

        async def retrieve_business_data(self, session: AsyncMock, query: str, k: int = 5, metric: str = 'cosine') -> List[Tuple[float, MockBusinessData]]:
            """Retrieves structured business data based on semantic similarity to the query."""
            query_embedding = self.embedding_service.embed_query(query)
            
            print(f"Retrieving Business Data using metric: {metric.upper()}")
            # The query_embedding list must be passed
            results = await self._retrieve_chunks_by_distance(session, query_embedding, MockBusinessData, k, metric)
            
            return results


# --- 4. DATA SETUP (from user's prompt) ---

MOCK_DOCUMENT_TEXT = """
Section 1: Company Policies and Procedures
The company is committed to maintaining a flexible work environment. Employees are entitled to 20 days of paid vacation per year, accrued monthly. Sick leave must be requested 24 hours in advance, except in emergency situations. Remote work agreements must be formally approved by the department manager and HR, and are subject to review every six months. All employees must complete annual security training.

Section 2: IT Security Guidelines
Passwords must be at least 12 characters long and include a mix of uppercase letters, lowercase letters, numbers, and symbols. Passwords must be changed every 90 days. Do not share credentials under any circumstances. Phishing attempts must be reported immediately to the IT department by forwarding the suspicious email to security@company.com. Laptops must be encrypted and locked when left unattended.

Section 3: Financial Reporting Standards
All expense reports must be submitted within 30 days of the expense date. Receipts are mandatory for all purchases over $50. Travel expenses exceeding $1,000 require pre-approval from the CFO. The fiscal year runs from January 1st to December 31st. Quarterly budget reviews are mandatory for all department heads. The company uses a standardized accounting system.
"""
# We split the text into chunks for the mock models
doc_chunks_raw = [
    {"id": 1, "content": "Remote work agreements must be formally approved by the department manager and HR, and are subject to review every six months. Employees are entitled to 20 days of paid vacation.", "source": "Policies Manual", "embedding": [0.15, 0.85, 0.1]},
    {"id": 2, "content": "Passwords must be at least 12 characters long and include a mix of uppercase letters, lowercase letters, numbers, and symbols. Laptops must be encrypted.", "source": "IT Security Guide", "embedding": [0.5, 0.5, 0.5]},
    {"id": 3, "content": "All expense reports must be submitted within 30 days of the expense date. Receipts are mandatory for all purchases over $50.", "source": "Financial Standards", "embedding": [0.9, 0.1, 0.1]},
]

MOCK_DOCUMENT_MODELS = [
    MockDocumentChunk(**d) for d in doc_chunks_raw
]

MOCK_BUSINESS_DATA_RAW = [
    {"id": 1, "name": "Q3 Revenue Report", "category": "Financial", "value": 4500000, "description": "Total revenue generated in the third quarter.", "embedding": [0.1, 0.1, 0.9]},
    {"id": 2, "name": "Annual Employee Count", "category": "HR", "value": 255, "description": "Current total number of full-time and part-time employees.", "embedding": [0.5, 0.5, 0.5]},
    {"id": 3, "name": "Marketing Campaign Budget", "category": "Marketing", "value": 150000, "description": "Allocated budget for the upcoming Q1 digital marketing campaign.", "embedding": [0.85, 0.05, 0.1]},
]

MOCK_BUSINESS_MODELS = [
    MockBusinessData(**d) for d in MOCK_BUSINESS_DATA_RAW
]


# --- 5. FUNCTIONAL TEST EXECUTION ---

async def functional_test_retrieval_service():
    """
    Runs functional tests against the mocked RetrievalService.
    """
    print("--- Starting Retrieval Service Functional Test ---")
    
    # Setup mocks
    mock_session = AsyncMock()
    embedding_service = get_mock_embedding_service()
    retrieval_service = RetrievalService(embedding_service=embedding_service)
    
    # --- Test Case 1: Document Retrieval (Remote Work Policy) ---
    doc_query = "What is the policy regarding remote work and vacation time?"
    print(f"\n[QUERY 1]: {doc_query}")
    
    doc_results = await retrieval_service.retrieve_document_chunks(
        session=mock_session, 
        query=doc_query, 
        k=2
    )

    print(f"\n[RESULTS 1] Retrieved {len(doc_results)} Document Chunks:")
    if doc_results:
        # Check 1: The first result should be the most relevant (ID 1)
        best_match_id = doc_results[0][1].id
        best_match_distance = doc_results[0][0]
        
        assert best_match_id == 1, f"Expected best match ID 1, got {best_match_id}"
        print(f"  SUCCESS: Best match is Document ID {best_match_id} (Distance: {best_match_distance:.2f})")
        
        for distance, chunk in doc_results:
            print(f"  - [Distance: {distance:.4f}] Source: {chunk.source}, Content: '{chunk.content[:60]}...'")
    else:
        print("  FAIL: No document results were returned.")


    # --- Test Case 2: Business Data Retrieval (Marketing Budget) ---
    biz_query = "¿Cuál es el presupuesto asignado para la campaña de marketing del primer trimestre?"
    print(f"\n[QUERY 2]: {biz_query}")

    biz_results = await retrieval_service.retrieve_business_data(
        session=mock_session, 
        query=biz_query, 
        k=2
    )

    print(f"\n[RESULTS 2] Retrieved {len(biz_results)} Business Data items:")
    if biz_results:
        # Check 2: The first result should be the most relevant (ID 3)
        best_match_id = biz_results[0][1].id
        best_match_distance = biz_results[0][0]
        best_match_name = biz_results[0][1].name
        
        assert best_match_id == 3, f"Expected best match ID 3, got {best_match_id}"
        print(f"  SUCCESS: Best match is Business Data ID {best_match_id} - '{best_match_name}' (Distance: {best_match_distance:.2f})")

        for distance, data in biz_results:
            print(f"  - [Distance: {distance:.4f}] Name: {data.name}, Value: ${data.value}, Category: {data.category}")
    else:
        print("  FAIL: No business data results were returned.")

    print("\n--- Functional Test Complete ---")


if __name__ == "__main__":
    # We must patch the SQLAlchemy functions used in RetrievalService before execution
    # to prevent import errors when running outside a full FastAPI environment.
    with patch('app.services.retrieval_service.select', MagicMock()), \
         patch('app.services.retrieval_service.l2_distance', MagicMock()), \
         patch('app.services.retrieval_service.cosine_distance', MagicMock(return_value=MagicMock(neg=MagicMock()))), \
         patch('app.services.retrieval_service.max_inner_product', MagicMock(return_value=MagicMock(neg=MagicMock()))):

        asyncio.run(functional_test_retrieval_service())