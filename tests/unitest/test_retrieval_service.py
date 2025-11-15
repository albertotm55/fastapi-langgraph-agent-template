import pytest
from unittest.mock import MagicMock, AsyncMock, patch
from typing import List, Tuple, Any

# Mock the database models and types from the application structure
class MockDocumentChunk:
    def __init__(self, id: int, content: str, source: str, embedding: list[float]):
        self.id = id
        self.content = content
        self.source = source
        self.embedding = embedding

class MockBusinessData:
    def __init__(self, id: int, name: str, category: str, value: Any, description: str, embedding: list[float]):
        self.id = id
        self.name = name
        self.category = category
        self.value = value
        self.description = description
        self.embedding = embedding

# Mocking the actual service class and dependencies
# NOTE: We use absolute imports for the service being tested
from app.services.retrieval_service import RetrievalService, IEmbeddingService

# --- Test Data and Mock Embeddings ---

# A simple, fixed dimension for mock embeddings
EMBEDDING_DIM = 3

# Define a query embedding that is CLUSTERED near the relevant data (ID 1 for Documents, ID 3 for Business)
QUERY_EMBEDDING_DOC = [0.1, 0.9, 0.1]  # Should be close to doc_data[1]
QUERY_EMBEDDING_BIZ = [0.8, 0.1, 0.1]  # Should be close to biz_data[3]

# Mock data records with synthetic embeddings
mock_document_data = [
    MockDocumentChunk(1, "Remote work agreements must be formally approved by the department manager and HR.", "Policies Manual", [0.15, 0.85, 0.1]), # Relevant (close to query)
    MockDocumentChunk(2, "Passwords must be at least 12 characters long.", "IT Security Guide", [0.5, 0.5, 0.5]), # Less Relevant
    MockDocumentChunk(3, "All expense reports must be submitted within 30 days.", "Financial Standards", [0.9, 0.1, 0.1]), # Least Relevant
]

mock_business_data = [
    MockBusinessData(1, "Q3 Revenue Report", "Financial", 4500000, "Total revenue generated.", [0.1, 0.1, 0.9]),
    MockBusinessData(2, "Annual Employee Count", "HR", 255, "Total number of employees.", [0.5, 0.5, 0.5]),
    MockBusinessData(3, "Marketing Campaign Budget", "Marketing", 150000, "Allocated budget for Q1.", [0.85, 0.05, 0.1]), # Relevant (close to query)
]

# --- Fixtures for Testing ---

@pytest.fixture
def mock_embedding_service():
    """Mocks the IEmbeddingService."""
    mock_service = MagicMock(spec=IEmbeddingService)
    
    # Configure the mock to return the relevant query embeddings
    def side_effect(query):
        if "remote work" in query.lower() or "vacation" in query.lower():
            return QUERY_EMBEDDING_DOC
        elif "budget" in query.lower() or "marketing" in query.lower():
            return QUERY_EMBEDDING_BIZ
        return [0.0] * EMBEDDING_DIM # Default embedding
        
    mock_service.embed_query.side_effect = side_effect
    return mock_service

@pytest.fixture
def retrieval_service(mock_embedding_service):
    """Provides an instance of the RetrievalService with mocked dependencies."""
    return RetrievalService(embedding_service=mock_embedding_service)


@pytest.fixture
def mock_async_session():
    """Mocks the SQLAlchemy AsyncSession and its execute method."""
    mock_session = AsyncMock()
    
    def execute_side_effect(stmt):
        """Simulates fetching data from the DB based on the model queried."""
        # Check which model class is being queried (DocumentChunk or BusinessData)
        
        # We need to peek into the statement structure to determine the model, 
        # as select() doesn't pass the model class directly to the mock, 
        # but rather constructs the statement based on it.
        
        # NOTE: This part is complex due to SQLAlchemy internals. We simplify 
        # by checking a known property (e.g., if the statement stringifies to 'DocumentChunk').
        
        # Simplification: we check the query text (or assume a consistent structure 
        # where the first model is DocumentChunk and the second is BusinessData).
        
        # Since the RetrievalService uses a standard select(), we mock the result object.
        
        class MockResult:
            def all(self):
                # Simulating a list of (distance, ModelInstance) tuples, sorted by distance
                # Distance is faked but ensures the relevant items appear first.
                
                # We assume the query for DocumentChunk is called first for 'document' query, 
                # and BusinessData for 'business' query.
                
                # Check if the query is more likely for Documents (Q1: low distance 0.05)
                if stmt.bind_arguments['mapper'] == 'DocumentChunk': 
                    # Mock response for Document Chunks, where ID 1 is the best match (lowest distance)
                    return [
                        (0.05, mock_document_data[0]), # Best match
                        (0.20, mock_document_data[1]), 
                        (0.80, mock_document_data[2]), # Worst match
                    ]
                
                # Check if the query is more likely for BusinessData (Q2: low distance 0.03)
                if stmt.bind_arguments['mapper'] == 'BusinessData':
                    # Mock response for Business Data, where ID 3 is the best match (lowest distance)
                    return [
                        (0.03, mock_business_data[2]), # Best match
                        (0.35, mock_business_data[1]),
                        (0.70, mock_business_data[0]), # Worst match
                    ]
                
                return [] # Should not happen

        return MockResult()
    
    # Patching the SQLAlchemy select method to return a known mock class name for identification
    with patch('app.db.models.DocumentChunk.__name__', new='DocumentChunk'), \
         patch('app.db.models.BusinessData.__name__', new='BusinessData'):
        
        # Patching the stmt creation logic (select) to include the model name in a predictable way
        def mock_select(*args):
            # In a real scenario, we'd inspect the args to find the model, but here 
            # we just add a mock bind argument to help the side_effect logic.
            # This is a very deep mock, so we keep it simple for demonstration:
            
            # The retrieval service imports DocumentChunk and BusinessData
            # We assume these are imported as the mock classes defined above
            
            # Since the real implementation uses SQLAlchemy's select(), 
            # we must mock the result of `session.execute(stmt)` to return `MockResult`.
            
            # We rely on the internal logic of the RetrievalService using the imported classes.
            # We need to simulate the SQLAlchemy select statement result object.
            
            # Let's rely on the mock `execute` to look at the statement's structure.
            
            # Simplified approach: We force the model name into the statement's bind arguments 
            # for the mock to identify which data set to return.
            stmt = MagicMock()
            
            # Identify the model class passed to select()
            model_class = None
            for arg in args:
                if isinstance(arg, type) and arg.__name__.startswith('Mock'):
                    model_class = arg.__name__
            
            # Set a mock bind argument based on the model class name
            stmt.bind_arguments = {'mapper': model_class.replace('Mock', '') if model_class else 'Unknown'}
            stmt.order_by.return_value = stmt
            stmt.limit.return_value = stmt
            return stmt

        # Patch the SQLAlchemy select function used internally by RetrievalService
        with patch('app.services.retrieval_service.select', side_effect=mock_select):
            mock_session.execute.side_effect = execute_side_effect
            yield mock_session

# --- Test Functions ---

@pytest.mark.asyncio
async def test_retrieve_document_chunks_success(retrieval_service, mock_async_session):
    """
    Tests successful retrieval of document chunks for a policy-related query.
    Expects the most relevant chunk (ID 1) to be returned first.
    """
    
    query = "What is the policy for remote work and vacation days?"
    
    # We rely on the mock_embedding_service to return QUERY_EMBEDDING_DOC for this query
    
    # Patch the real models with our mocks during the test execution
    with patch('app.services.retrieval_service.DocumentChunk', MockDocumentChunk), \
         patch('app.services.retrieval_service.BusinessData', MockBusinessData):
        
        results: List[Tuple[float, MockDocumentChunk]] = await retrieval_service.retrieve_document_chunks(
            session=mock_async_session, query=query, k=3, metric='cosine'
        )

    assert len(results) == 3
    
    # Verify the results are ordered by distance (lowest score first)
    distances = [dist for dist, _ in results]
    assert distances[0] < distances[1] < distances[2]
    
    # Verify the best matching content (ID 1) is at the top (lowest distance)
    best_match: MockDocumentChunk = results[0][1]
    assert "Remote work agreements" in best_match.content
    assert best_match.id == 1
    
    print(f"\nDocument Test Passed. Best Match Distance: {results[0][0]}")


@pytest.mark.asyncio
async def test_retrieve_business_data_success(retrieval_service, mock_async_session):
    """
    Tests successful retrieval of business data for a financial/budget query.
    Expects the most relevant data item (ID 3) to be returned first.
    """
    
    query = "How much budget is allocated for the digital campaign in Q1?"
    
    # We rely on the mock_embedding_service to return QUERY_EMBEDDING_BIZ for this query
    
    # Patch the real models with our mocks during the test execution
    with patch('app.services.retrieval_service.DocumentChunk', MockDocumentChunk), \
         patch('app.services.retrieval_service.BusinessData', MockBusinessData):
        
        results: List[Tuple[float, MockBusinessData]] = await retrieval_service.retrieve_business_data(
            session=mock_async_session, query=query, k=2, metric='cosine'
        )

    assert len(results) == 2
    
    # Verify the results are ordered by distance (lowest score first)
    distances = [dist for dist, _ in results]
    assert distances[0] < distances[1] 
    
    # Verify the best matching content (ID 3) is at the top (lowest distance)
    best_match: MockBusinessData = results[0][1]
    assert best_match.name == "Marketing Campaign Budget"
    assert best_match.value == 150000
    assert best_match.id == 3

    print(f"\nBusiness Data Test Passed. Best Match Distance: {results[0][0]}")

@pytest.mark.asyncio
async def test_unsupported_metric_raises_error(retrieval_service, mock_async_session):
    """Tests that the service raises a ValueError for an unsupported metric."""
    
    query = "dummy query"
    
    with pytest.raises(ValueError, match="Unsupported distance metric: hamming"):
        await retrieval_service.retrieve_document_chunks(
            session=mock_async_session, query=query, metric='hamming'
        )