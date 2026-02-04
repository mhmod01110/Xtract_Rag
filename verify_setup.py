"""
Startup verification script for PetroRAG.
Checks all components: MongoDB, Qdrant, Embeddings, LLM.
"""
import asyncio
import sys
from pathlib import Path

# Add project to path
sys.path.insert(0, str(Path(__file__).parent))


async def check_mongodb():
    """Check MongoDB connection."""
    print("\n📦 Checking MongoDB...")
    try:
        from app.database.mongodb import MongoDBManager
        
        db = MongoDBManager()
        await db.connect()
        print("   ✅ MongoDB connected successfully")
        await db.disconnect()
        return True
    except Exception as e:
        print(f"   ❌ MongoDB failed: {e}")
        print("   💡 Make sure MongoDB is running: mongod")
        return False


def check_qdrant():
    """Check Qdrant connection."""
    print("\n🔍 Checking Qdrant...")
    try:
        from qdrant_client import QdrantClient
        from app.config import get_settings
        
        settings = get_settings()
        client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port
        )
        collections = client.get_collections()
        print(f"   ✅ Qdrant connected. Collections: {len(collections.collections)}")
        return True
    except Exception as e:
        print(f"   ❌ Qdrant failed: {e}")
        print("   💡 Start Qdrant: docker run -p 6333:6333 qdrant/qdrant")
        return False


def check_embeddings():
    """Check embedding model."""
    print("\n🧠 Checking Embeddings (BGE)...")
    try:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from app.config import get_settings
        
        settings = get_settings()
        print(f"   Loading model: {settings.embedding_model}")
        
        embed_model = HuggingFaceEmbedding(model_name=settings.embedding_model)
        test_embedding = embed_model.get_text_embedding("Hello world test")
        
        print(f"   ✅ Embeddings working. Dimension: {len(test_embedding)}")
        return True
    except Exception as e:
        print(f"   ❌ Embeddings failed: {e}")
        print("   💡 Install: pip install llama-index-embeddings-huggingface")
        return False


def check_llm():
    """Check LLM (GROQ) API."""
    print("\n🤖 Checking LLM (GROQ API)...")
    try:
        from app.config import get_settings
        
        settings = get_settings()
        
        if not settings.groq_api_key:
            print("   ⚠️ GROQ_API_KEY not set in .env")
            print("   💡 Get your API key at: https://console.groq.com")
            return False
        
        import os
        os.environ["GROQ_API_KEY"] = settings.groq_api_key
        
        from groq import Groq
        
        # Initialize without extra kwargs for compatibility
        client = Groq()
        
        # Quick test
        response = client.chat.completions.create(
            model="qwen/qwen3-32b",  # Use smaller model for test
            messages=[{"role": "user", "content": "Say 'OK' only"}],
            max_tokens=5
        )
        
        print(f"   ✅ GROQ API working. Response: {response.choices[0].message.content}")
        return True
    except Exception as e:
        print(f"   ❌ LLM failed: {e}")
        print("   💡 Try: pip install --upgrade groq")
        return False


def check_env_file():
    """Check .env file exists."""
    print("\n📄 Checking Environment...")
    env_path = Path(__file__).parent / ".env"
    
    if not env_path.exists():
        print("   ⚠️ .env file not found!")
        print("   💡 Copy .env.example to .env and configure it")
        
        example_path = Path(__file__).parent / ".env.example"
        if example_path.exists():
            print(f"   📋 Run: copy .env.example .env")
        return False
    
    print("   ✅ .env file found")
    return True


def check_directories():
    """Check required directories exist."""
    print("\n📁 Checking Directories...")
    from app.config import get_settings
    
    settings = get_settings()
    settings.ensure_directories()
    
    print(f"   ✅ Upload dir: {settings.upload_dir}")
    print(f"   ✅ Images dir: {settings.images_dir}")
    return True


def check_image_embeddings():
    """Check image embedding capabilities."""
    print("\n🖼️ Checking Image Embeddings...")
    try:
        from app.services.image_embedder import get_image_embedder
        
        embedder = get_image_embedder()
        embedder.initialize()
        
        if embedder._use_fallback:
            print("   ⚠️ BGE-Visualized not available, using fallback text embeddings")
            print("   💡 For full image embedding support:")
            print("      1. git clone https://github.com/FlagOpen/FlagEmbedding.git")
            print("      2. cd FlagEmbedding/research/visual_bge && pip install -e .")
            print("      3. Download weights: Visualized_base_en_v1.5.pth")
            return True  # Still passes - fallback works
        
        # Test image embedding with text
        test_emb = embedder.embed_text("A test image of a chart")
        if test_emb:
            print(f"   ✅ Image embeddings working. Dimension: {len(test_emb)}")
            return True
        else:
            print("   ⚠️ Image embedding returned None")
            return True  # Non-critical
            
    except Exception as e:
        print(f"   ⚠️ Image embeddings check failed: {e}")
        print("   💡 This is optional - section-based retrieval still works")
        return True  # Non-critical, don't fail startup


async def main():
    """Run all checks."""
    print("=" * 50)
    print("🚀 PetroRAG Startup Verification")
    print("=" * 50)
    
    results = {}
    
    # Check environment first
    results["env"] = check_env_file()
    results["dirs"] = check_directories()
    
    # Check services
    results["mongodb"] = await check_mongodb()
    results["qdrant"] = check_qdrant()
    results["embeddings"] = check_embeddings()
    results["image_emb"] = check_image_embeddings()
    results["llm"] = check_llm()
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Summary")
    print("=" * 50)
    
    all_passed = all(results.values())
    
    for name, passed in results.items():
        status = "✅" if passed else "❌"
        print(f"   {status} {name.upper()}")
    
    print()
    if all_passed:
        print("🎉 All checks passed! Ready to start the server.")
        print("\n   Run: uvicorn app.main:app --reload")
        print("   API docs: http://localhost:8000/docs")
    else:
        print("⚠️ Some checks failed. Fix the issues above before starting.")
    
    return all_passed


if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)
