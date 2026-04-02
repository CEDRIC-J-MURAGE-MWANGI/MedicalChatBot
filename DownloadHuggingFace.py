import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Correct import for LangChain HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings

# Step 1: Extract data from the PDF file
def load_pdf_file(data_dir):
    loader = DirectoryLoader(data_dir, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents

# Corrected usage
extracted_data = load_pdf_file('Data/')

# Step 2: Split the data into text chunks
def text_split(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    text_chunks = text_splitter.split_documents(documents)
    return text_chunks

text_chunks = text_split(extracted_data)
print("Length of Text Chunks:", len(text_chunks))

# Step 3: Load HuggingFace embeddings model (automatically downloads if not cached)
def download_hugging_face_embeddings():
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings

embeddings = download_hugging_face_embeddings()

# Step 4: Test embedding a sentence
query_result = embeddings.embed_query("Hello World")
print("Length of the embedding vector:", len(query_result))
print("Embedding vector snippet:", query_result[:5])
