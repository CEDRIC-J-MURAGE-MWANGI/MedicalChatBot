#Creating the index
from pinecone.grpc import PineconeGRPC as Pinecone
from pinecone import ServerlessSpec
import os

pc = Pinecone(api_key="pcsk_4MM3kG_LQyiTuftHzuEAcTTJY9nd7eQ7jJZBVbHRE2zqRNxPHmAw6qF5vfUwancGzVS1hM")

index_name = "MedicalBot"

pc.create_index(
    name = index_name,
    dimension=384,
    metric="cosine",
    spec = ServerlessSpec(
            cloud="aws",
            region="us-east-1"
    )
)