from sqlalchemy import create_engine, Column, Integer, String, Text
from sqlalchemy.orm import declarative_base, sessionmaker
from pgvector.sqlalchemy import Vector

from app.core.config import settings


EMBEDDING_DIMENSION = settings.MODEL_EMBEDDING_DIMENSION
if EMBEDDING_DIMENSION <= 0:
    raise ValueError(
        "ERROR: MODEL_EMBEDDING_DIMENSION debe ser > 0. "
        "Asegúrate de que esté configurado en tu archivo .env y que settings.py lo lea."
    )

Base = declarative_base()

class DocumentChunk(Base):
    __tablename__ = 'document_chunks'

    id = Column(Integer, primary_key=True, index=True)
    content = Column(Text, nullable=False)
    source = Column(String, index=True)
    embedding = Column(Vector(EMBEDDING_DIMENSION), nullable=False)

    def __repr__(self):
        return f"<DocumentChunk(id={self.id}, source='{self.source}')>"

class BusinessData(Base):
    __tablename__ = 'business_data'

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, index=True)
    category = Column(String)
    value = Column(Integer)
    description = Column(String)
    embedding = Column(Vector(EMBEDDING_DIMENSION), nullable=True)

    def __repr__(self):
        return f"<BusinessData(id={self.id}, name='{self.name}', category='{self.category}')>"
