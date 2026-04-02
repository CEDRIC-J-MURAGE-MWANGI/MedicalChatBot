# app.py

import os
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables from .env (optional)
load_dotenv()

# Set API keys
os.environ["PINECONE_API_KEY"] = os.getenv("PINECONE_API_KEY", "***********************************")
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY", "*****************")
# replace with your actual key

# Initialize Flask
app = Flask(__name__)

# Setup index and embeddings
index_name = "medicalbot"

def load_embeddings():
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    return HuggingFaceEmbeddings(model_name=model_name)

embeddings = load_embeddings()

# Load Pinecone index
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

# Build RAG chain
retriever = docsearch.as_retriever(search_type="similarity", search_kwargs={"k": 3})
llm = OpenAI(temperature=0.4, max_tokens=500)

system_prompt = (
    "You are a helpful and medically accurate assistant. "
    "Use the following context to answer the user’s medical question. "
    "If you don't know the answer, say so. Be brief and clear.\n\n{context}"
)

prompt = ChatPromptTemplate.from_messages([
    (system_prompt),
    ("human", "{input}")
])

qa_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, qa_chain)

# Flask routes
@app.route("/")
def index():
    return render_template("chat.html")

@app.route("/get", methods=["POST"])
def chat():
    user_input = request.form["msg"]
    response = rag_chain.invoke({"input": user_input})
    return str(response["answer"])

# Run app
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
