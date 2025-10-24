
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain import PromptTemplate

os.environ["GOOGLE_API_KEY"] = "AIzaSyB_Qo41n54XsBe_EounsclD1e_ahQChIx8"

app = FastAPI(title="RAG LLM Assistant API")

class QueryRequest(BaseModel):
    text: str

prompt = PromptTemplate(
    template="You are a helpful assistant. Tell me about this text: {text}",
    input_variables=["text"]
)
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
runnable_chain = prompt | llm 

@app.post("/ask")
def ask_llm(request: QueryRequest):
    try:
        result = runnable_chain.invoke({"text": request.text})
        return {"input": request.text, "output": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def root():
    return {"message": "RAG LLM Assistant API is running."}

# ===== To run: uvicorn app:app --reload =====
