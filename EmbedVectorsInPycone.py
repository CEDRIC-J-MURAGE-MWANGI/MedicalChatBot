import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
import pinecone

# ✅ Step 0: Set Pinecone API key as environment variable
os.environ["PINECONE_API_KEY"] = "pcsk_2sdevN_Gqjxt2nqPzurK57acCpHAJHYQ8D1eBGnYKRjiNSsHU96FnzTzo55zC18eX33zrE"
# 🧠 Replace with your actual index name and environment (from Pinecone dashboard)
index_name = "medicalbot"
pinecone_env = "aped-4627-b74a"  # this is likely your index name; not environment. Replace if needed.

# Step 1: Load PDF files
def load_pdf_file(data_dir):
    loader = DirectoryLoader(data_dir, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents

extracted_data = load_pdf_file('Data/')

# Step 2: Split the text into chunks
def text_split(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    text_chunks = text_splitter.split_documents(documents)
    return text_chunks

text_chunks = text_split(extracted_data)
print("Length of Text Chunks:", len(text_chunks))

# Step 3: Load HuggingFace Embeddings
def load_cached_embeddings():
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings

embeddings = load_cached_embeddings()

# Step 4: Test the embeddings
query_result = embeddings.embed_query("Hello World")
print("Length of the embedding vector:", len(query_result))
print("Embedding vector snippet:", query_result[:5])

# Step 5: Connect and upsert to Pinecone using LangChain wrapper
docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=index_name,
    embedding=embeddings
)

print("✅ Text chunks embedded and upserted into Pinecone successfully.")
