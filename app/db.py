from motor.motor_asyncio import AsyncIOMotorClient
from app.config import settings

client: AsyncIOMotorClient = None


async def get_database():
    return client[settings.MONGODB_DATABASE]


async def connect_to_mongo():
    global client
    client = AsyncIOMotorClient(settings.MONGODB_URI)
    print(f"  Connected to MongoDB: {settings.MONGODB_DATABASE}")


async def close_mongo_connection():
    global client
    if client:
        client.close()
        print("  Closed MongoDB connection")
