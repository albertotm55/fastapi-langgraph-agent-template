from typing import List, Tuple, Union

import numpy as np
from sqlalchemy.future import select
from sqlalchemy.ext.asyncio import AsyncSession
from pgvector.sqlalchemy import l2_distance, cosine_distance, max_inner_product

from app.rag.models import DocumentChunk, BusinessData
from app.rag.embedding_service import get_embedding_service, IEmbeddingService

class RetrievalService:
    """
    Service for performing vector similarity search (RAG) against the database.
    This service is designed to be fully asynchronous and requires an AsyncSession
    to be injected into its retrieval methods.
    """
    def __init__(self, embedding_service: IEmbeddingService):
        self.embedding_service = embedding_service

    async def _retrieve_chunks_by_distance(
        self,
        session: AsyncSession,
        query_embedding: list[float],
        model_class: Union[type[DocumentChunk], type[BusinessData]],
        k: int = 5,
        metric: str = 'cosine'
    ) -> List[Tuple[float, Union[DocumentChunk, BusinessData]]]:
        
        vector_column = model_class.embedding
        
        # Determine the distance operator based on the metric
        match metric.lower():
            case 'cosine':
                # Cosine distance: lower is better (0.0 means perfect match)
                distance_operator = cosine_distance(vector_column, query_embedding)
                order_by = distance_operator
            case 'l2':
                # L2 distance (Euclidean): lower is better
                distance_operator = l2_distance(vector_column, query_embedding)
                order_by = distance_operator
            case 'ip' | 'inner_product':
                # Max Inner Product: higher is better, so we negate for ASC ordering
                distance_operator = max_inner_product(vector_column, query_embedding)
                # To order by distance (closest first), we order by the NEGATIVE of IP
                order_by = distance_operator.neg()
            case _:
                raise ValueError(f"Unsupported distance metric: {metric}")

        # The distance operator is also used to calculate the score
        stmt = (
            select(
                model_class,
                distance_operator.label('distance')
            )
            .order_by(order_by)
            .limit(k)
        )
        
        # Execute the statement asynchronously
        result = await session.execute(stmt)
        
        # rows returns (ModelInstance, distance_float)
        rows = result.all()
        
        results = []
        for row in rows:
            results.append((row.distance, row[0]))
        
        return results

    async def retrieve_document_chunks(self, session: AsyncSession, query: str, k: int = 5, metric: str = 'cosine') -> List[Tuple[float, DocumentChunk]]:
        """Retrieves document chunks based on semantic similarity to the query."""
        query_embedding = self.embedding_service.embed_query(query).tolist()
        
        print(f"Retrieving Document Chunks using metric: {metric.upper()}")
        results = await self._retrieve_chunks_by_distance(session, query_embedding, DocumentChunk, k, metric)
            
        return results

    async def retrieve_business_data(self, session: AsyncSession, query: str, k: int = 5, metric: str = 'cosine') -> List[Tuple[float, BusinessData]]:
        """Retrieves structured business data based on semantic similarity to the query."""
        query_embedding = self.embedding_service.embed_query(query).tolist()
        
        print(f"Retrieving Business Data using metric: {metric.upper()}")
        results = await self._retrieve_chunks_by_distance(session, query_embedding, BusinessData, k, metric)
        
        return results

# Dependency Injection for Retrieval Service
def get_retrieval_service() -> RetrievalService:
    # We load the Embedding Service once, as it's synchronous and stateless
    embedding_service = get_embedding_service(local=True)
    return RetrievalService(embedding_service=embedding_service)