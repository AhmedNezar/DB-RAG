from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import JSONLoader
from langchain_core.documents import Document
import os
import json

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite")
# embedding = OllamaEmbeddings(model="llama3.1:8b")
embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_store = InMemoryVectorStore(embedding=embedding)

script_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(script_dir, "fewshots.json")

loader = JSONLoader(
    file_path=file_path,
    jq_schema=".[]",
    text_content=False
)

docs = loader.load()


processed_docs = []
for doc in docs:
    data = json.loads(doc.page_content)
    processed_docs.append(
        Document(
            page_content=data["naturalQuestion"],
            metadata={"sql": data["sqlQuery"]}
        )
    )

documents_ids = vector_store.add_documents(documents=processed_docs)

def retrieve_context(query: str):
    """Retrieve document to help answer a query"""
    retrieved_docs = vector_store.similarity_search(query, k=3)
    serialized = "\n\n".join(
        f"Question: {doc.page_content}\nQuery: {doc.metadata["sql"]}"
        for doc in retrieved_docs
    )
    return serialized