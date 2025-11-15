import asyncio
import asyncpg
from sqlalchemy import text
from app.core.config import settings

async def create_database_if_not_exists():
    """
    Creates the database if it doesn't exist.
    Connects to the default 'postgres' database to create a new one.
    """
    # Parse the database URL to extract components
    # Example: postgresql+asyncpg://user:pass@host:port/dbname
    url = settings.DATABASE_URL.replace('postgresql+asyncpg://', '')
    
    # Split credentials and host info
    if '@' in url:
        credentials, host_info = url.split('@')
        user, password = credentials.split(':')
        host_db = host_info.split('/')
        host_port = host_db[0]
        
        if ':' in host_port:
            host, port = host_port.split(':')
        else:
            host = host_port
            port = '5432'
        
        target_db = host_db[1] if len(host_db) > 1 else 'postgres'
    else:
        raise ValueError("Invalid database URL format")
    
    print(f"Checking if database '{target_db}' exists...")
    
    # Connect to the default 'postgres' database
    conn = await asyncpg.connect(
        user=user,
        password=password,
        host=host,
        port=port,
        database='postgres'
    )
    
    try:
        # Check if database exists
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1",
            target_db
        )
        
        if not exists:
            print(f"Database '{target_db}' does not exist. Creating...")
            # Note: CREATE DATABASE cannot run inside a transaction
            await conn.execute(f'CREATE DATABASE "{target_db}"')
            print(f"✅ Database '{target_db}' created successfully!")
            
            # Connect to the new database to create extensions
            await conn.close()
            conn = await asyncpg.connect(
                user=user,
                password=password,
                host=host,
                port=port,
                database=target_db
            )
            
            # Create pgvector extension
            await conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
            print("✅ pgvector extension created!")
        else:
            print(f"✅ Database '{target_db}' already exists.")
            
            # Ensure pgvector extension exists
            await conn.close()
            conn = await asyncpg.connect(
                user=user,
                password=password,
                host=host,
                port=port,
                database=target_db
            )
            await conn.execute('CREATE EXTENSION IF NOT EXISTS vector')
            print("✅ pgvector extension verified.")
            
    finally:
        await conn.close()

async def create_tables():
    """
    Creates all tables defined in SQLAlchemy models.
    """
    from app.database.session import engine
    from app.rag.models import Base  # Asume que tienes Base importando todos los modelos
    
    print("Creating database tables...")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("✅ Tables created successfully!")

async def initialize_database():
    """
    Complete database initialization: create database, extensions, and tables.
    """
    await create_database_if_not_exists()
    await create_tables()
    print("\n✅ Database initialization complete!")

if __name__ == '__main__':
    asyncio.run(initialize_database())