import os
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Step 0: Set your API keys
os.environ["PINECONE_API_KEY"] = "****************"
os.environ["OPENAI_API_KEY"] = "*********"  # 🔑 Replace this with your actual OpenAI key

# Pinecone setup
index_name = "medicalbot"

# Step 1: Load HuggingFace Embeddings (same used earlier when uploading to Pinecone)
def load_cached_embeddings():
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return embeddings

embeddings = load_cached_embeddings()

# Step 2: Load existing index from Pinecone (skip embedding again)
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

# Step 3: Create LLM
llm = OpenAI(temperature=0.4, max_tokens=500)

# Step 4: Create retrieval-augmented generation (RAG) chain
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, say that you "
    "don't know. Use three sentences maximum and keep the "
    "answer concise.\n\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
retriever = docsearch.as_retriever()
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# Step 5: Ask a question
response = rag_chain.invoke({"input": "What is Cardiac catheterization"})
print("Answer:", response["answer"])
