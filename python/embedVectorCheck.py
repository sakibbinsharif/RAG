from ollamaCheck import call_Chat, call_Embed
from chunkCheck import chunk_texts
import chromadb

chunks = chunk_texts("sample_Data", chunk_size=1200, chunk_overlap=200)
print(f"Total chunks created: {len(chunks)}")

embeddingVectors = call_Embed(chunks)

client = chromadb.PersistentClient(path="./chromaDB")
collection = client.get_or_create_collection(name="embeddings")
collection.add(
    embeddings=embeddingVectors,
    documents=chunks,
    metadatas=[{"source": f"chunk_{i}"} for i in range(len(chunks))],
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

question = "what is amazon return policy?"
questionEmbedding = call_Embed([question])[0]

results = collection.query(
    query_embeddings=[questionEmbedding], n_results = 3
    )
