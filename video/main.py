# ----------------------------------------
# Imports
# ----------------------------------------
import os
from fastapi import FastAPI
from pydantic import BaseModel
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from urllib.parse import urlparse, parse_qs
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
import nest_asyncio
import asyncio

# ----------------------------------------
# Load environment variables
# ----------------------------------------
from dotenv import load_dotenv
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "YOUR_GOOGLE_API_KEY")
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

# Patch asyncio for server
nest_asyncio.apply()

# ----------------------------------------
# FastAPI app
# ----------------------------------------
app = FastAPI(title="YouTube Transcript + Gemini Chat API",
              description="Ask questions from YouTube videos using timestamps",
              version="1.0")

# ----------------------------------------
# Request model
# ----------------------------------------
class QueryRequest(BaseModel):
    youtube_url: str
    timestamp: float = None
    question: str

# ----------------------------------------
# Helper: extract video ID
# ----------------------------------------
def extract_video_id(url: str) -> str:
    parsed_url = urlparse(url)
    if parsed_url.hostname == "youtu.be":
        return parsed_url.path[1:]
    elif parsed_url.hostname in ["www.youtube.com", "youtube.com"]:
        return parse_qs(parsed_url.query).get("v", [None])[0]
    return None

# ----------------------------------------
# Route: Ask question
# ----------------------------------------
@app.post("/ask")
def ask_youtube(request: QueryRequest):
    try:
        video_id = extract_video_id(request.youtube_url)
        if not video_id:
            return {"error": "Invalid YouTube URL!"}

        # Fetch transcript
        transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=["en"])
        transcript_text = " ".join([t["text"] for t in transcript_list])

        # Split transcript into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        chunks = splitter.split_text(transcript_text)

        # Create embeddings and vector store
        embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vector_store = FAISS.from_texts(chunks, embedding_model)

        # Create retriever
        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 5})
        docs = retriever.get_relevant_documents(request.question)
        context_text = "\n\n".join([d.page_content for d in docs])

        # Initialize Gemini LLM
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=GOOGLE_API_KEY)

        # Prompt template
        prompt = PromptTemplate(
            template="""
You are a helpful AI assistant.
Answer only from the provided transcript context.
If the context is insufficient, just say you don't know.

Context:
{context}

Question:
{question}
""",
            input_variables=['context', 'question']
        )

        final_prompt = prompt.format(context=context_text, question=request.question)

        # Run LLM safely with asyncio
        answer = asyncio.get_event_loop().run_until_complete(llm.apredict(final_prompt))

        # Optional: find closest transcript chunk for timestamp
        timestamp_text = None
        if request.timestamp is not None:
            closest_chunk = min(transcript_list, key=lambda t: abs(t["start"] - request.timestamp))
            timestamp_text = closest_chunk["text"]

        return {
            "video_id": video_id,
            "question": request.question,
            "answer": answer,
            "timestamp_text": timestamp_text,
            "transcript_preview": transcript_text[:500] + "..."
        }

    except TranscriptsDisabled:
        return {"error": "Transcript is disabled for this video."}
    except Exception as e:
        return {"error": f"An error occurred: {e}"}
