import chromadb


vector1 = [0.12, 0.45, 0.78]
vector2 = [0.22, 0.55, 0.68]

client = chromadb.PersistentClient(path="./chromaDB")
collection = client.get_or_create_collection(name="test_collection")
# collection.add(
#     embeddings=[vector1, vector2],
#     documents=["Document 1", "Document 2"],
#     metadatas=[{"source": "doc1"}, {"source": "doc2"}],
#     ids=["doc1", "doc2"]
# )
results = collection.query(
    query_embeddings=[[0.22, 0.40, 0.78]], n_results=1)

print (f"Results: {results}")