from collections.abc import AsyncGenerator
from sqlalchemy.pool import AsyncAdaptedQueuePool
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from app.core.config import settings

engine = create_async_engine(
    settings.DATABASE_URL,
    # pool_size=settings.POOL_SIZE,
    # max_overflow=settings.MAX_OVERFLOW,
    # pool_recycle=settings.POOL_RECYCLE,
    # echo=settings.DEBUG,
    # poolclass=AsyncAdaptedQueuePool,
    pool_pre_ping=True,
    #future=True,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
    #future=True,
    class_=AsyncSession,
)


async def get_session() -> AsyncGenerator[AsyncSession]:
    async with AsyncSessionLocal() as session:
        yield session
