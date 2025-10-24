from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnableMap
import os
import time

# -----------------------------
# Environment
# -----------------------------
os.environ["GOOGLE_API_KEY"] = "AIzaSyB_Qo41n54XsBe_EounsclD1e_ahQChIx8"

# -----------------------------
# FastAPI
# -----------------------------
app = FastAPI(title="WebBaseLoader + RAG API with Batching")

class QueryRequest(BaseModel):
    url: str
    question: str

# -----------------------------
# Configuration
# -----------------------------
EMBED_BATCH_SIZE = 10      # how many chunks per embedding batch
EMBED_SLEEP_SEC = 8      # delay between batches to avoid 429
RAG_K = 5                 # number of documents to retrieve

@app.post("/ask_from_web")
def ask_from_web(request: QueryRequest):
    url = request.url
    question = request.question

    try:
        # -----------------------------
        # Load and split documents
        # -----------------------------
        loader = WebBaseLoader(url)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        # -----------------------------
        # Batch embeddings to avoid quota error
        # -----------------------------
        embeddings_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vectorstore_chunks = []

        for i in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[i:i+EMBED_BATCH_SIZE]
            batch_vs = FAISS.from_documents(batch, embeddings_model)
            vectorstore_chunks.append(batch_vs)

            # Sleep to avoid rate limit errors
            if i + EMBED_BATCH_SIZE < len(chunks):
                time.sleep(EMBED_SLEEP_SEC)

        # Merge FAISS vectorstores
        if len(vectorstore_chunks) == 1:
            vectorstore = vectorstore_chunks[0]
        else:
            vectorstore = vectorstore_chunks[0]
            for vs in vectorstore_chunks[1:]:
                vectorstore.merge_from(vs)

        retriever = vectorstore.as_retriever(search_kwargs={"k": RAG_K})

        # -----------------------------
        # Prompt + LLM
        # -----------------------------
        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""
You are a helpful AI assistant. Use the following context to answer the question.
Context:
{context}
Question:
{question}
Answer:
"""
        )

        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")

        runnable_pipeline = (
            RunnableMap({
                "context": lambda q: "\n\n".join(
                    doc.page_content for doc in retriever.get_relevant_documents(q)
                ),
                "question": lambda q: q
            }) 
            | prompt_template 
            | llm
        )

        # -----------------------------
        # Invoke pipeline
        # -----------------------------
        result = runnable_pipeline.invoke(question)
        return {"answer": str(result)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
