from fastapi import FastAPI, HTTPException, UploadFile, File, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uvicorn
import os
import json
import re
import io
import sqlite3
from datetime import datetime
import uuid
from pypdf import PdfReader
from typing import List, Dict, Any
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI(title="Personalized Learning Tutor - AI Powered")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Lightweight RAG system
class KeywordRAGSystem:
    def __init__(self, persistence_file="rag_data.json"):
        self.documents = [] 
        self.indexed_files = {}
        self.persistence_file = persistence_file
        self._load_from_disk()

    def _save_to_disk(self):
        try:
            data_to_save = {
                "documents": [{"content": d["content"], "metadata": d["metadata"]} for d in self.documents],
                "files": self.indexed_files
            }
            with open(self.persistence_file, 'w') as f:
                json.dump(data_to_save, f)
        except Exception as e:
            print(f"Error saving: {e}")

    def _load_from_disk(self):
        if os.path.exists(self.persistence_file):
            try:
                with open(self.persistence_file, 'r') as f:
                    data = json.load(f)
                if isinstance(data, list):
                    docs = data
                    self.indexed_files = {}
                else:
                    docs = data.get("documents", [])
                    self.indexed_files = data.get("files", {})
                self.documents = []
                for e in docs:
                    self.documents.append({
                        "content": e["content"], 
                        "metadata": e["metadata"], 
                        "tokens": set(re.findall(r'\w+', e["content"].lower()))
                    })
            except Exception as e:
                print(f"Error loading: {e}")

    def clear_memory(self):
        self.documents = []
        self.indexed_files = {}
        if os.path.exists(self.persistence_file):
            os.remove(self.persistence_file)

    def ingest_document(self, file_content: bytes, filename: str):
        pdf = PdfReader(io.BytesIO(file_content))
        current_text = ""
        chunks = 0
        for page in pdf.pages:
            extracted = page.extract_text()
            if extracted:
                current_text += re.sub(r'\s+', ' ', extracted).strip() + " "
        
        # Simple chunking
        chunk_size = 800
        for i in range(0, len(current_text), chunk_size):
            chunk = current_text[i:i+chunk_size]
            self.documents.append({
                "content": chunk,
                "metadata": {"source": filename, "chunk_id": chunks},
                "tokens": set(re.findall(r'\w+', chunk.lower()))
            })
            chunks += 1
        
        self.indexed_files[filename] = chunks
        self._save_to_disk()
        return chunks

    def retrieve_relevant_notes(self, query: str, n_results: int = 3) -> List[Dict[str, Any]]:
        query_tokens = set(re.findall(r'\w+', query.lower()))
        if not query_tokens: return []
        scored_docs = []
        for doc in self.documents:
            score = len(query_tokens.intersection(doc["tokens"]))
            if score > 0:
                scored_docs.append({"content": doc["content"], "metadata": doc["metadata"], "score": score})
        return sorted(scored_docs, key=lambda x: x["score"], reverse=True)[:n_results]

# Conversational Agent with Long-term Memory concepts
class ConversationalAgent:
    def __init__(self):
        self.model = genai.GenerativeModel('models/gemini-flash-latest')
        
    async def generate_response(self, question: str, context: List[Dict[str, Any]]) -> Dict[str, Any]:
        context_text = "\n".join([f"Source: {d['metadata']['source']}\nContent: {d['content']}" for d in context])
        
        prompt = f"""
        You are a Personalized Learning Tutor. Your goal is to explain concepts clearly with examples.
        
        Context from student's notes:
        {context_text}
        
        Student Question: {question}
        
        Provide:
        1. A clear explanation based on the context.
        2. Real-world examples.
        3. A confidence score (0-1).
        4. Related topics for follow-up.
        
        Format your response as a JSON string with keys: 'answer', 'examples', 'confidence', 'topics'.
        """
        
        try:
            response = self.model.generate_content(prompt)
            # Find JSON in response
            match = re.search(r'\{.*\}', response.text, re.DOTALL)
            if match:
                return json.loads(match.group())
            return {"answer": response.text, "examples": [], "confidence": 0.5, "topics": []}
        except Exception as e:
            return {"answer": f"Error: {str(e)}", "examples": [], "confidence": 0, "topics": []}

# Progress Tracker (Long-term Memory)
class ProgressTracker:
    def __init__(self, db_path="learning_progress.db"):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("CREATE TABLE IF NOT EXISTS progress (id TEXT PRIMARY KEY, question TEXT, timestamp TEXT, topics TEXT)")
        conn.commit()
        conn.close()

    def track(self, question: str, topics: List[str]):
        conn = sqlite3.connect(self.db_path)
        row_id = str(uuid.uuid4())
        ts = datetime.now().isoformat()
        conn.execute("INSERT INTO progress (id, question, timestamp, topics) VALUES (?, ?, ?, ?)", 
                     (row_id, question, ts, json.dumps(topics)))
        conn.commit()
        conn.close()

rag_system = KeywordRAGSystem()
agent = ConversationalAgent()
tracker = ProgressTracker()

class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    answer: str
    examples: List[str]
    topics: List[str]
    confidence: float
    retrieved_context: List[Dict[str, Any]]

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/files")
async def list_files():
    return {"files": [{"name": k, "chunks": v} for k, v in rag_system.indexed_files.items()]}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="PDFs only")
    content = await file.read()
    num_chunks = rag_system.ingest_document(content, file.filename)
    return {"status": "success", "filename": file.filename, "chunks": num_chunks}

@app.post("/reset")
async def reset_notes():
    rag_system.clear_memory()
    return {"status": "success"}

@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    # 1. RAG retrieves notes
    docs = rag_system.retrieve_relevant_notes(request.question)
    
    # 2. GenAI explains with examples
    ai_resp = await agent.generate_response(request.question, docs)
    
    # 3. Agent tracks learning progress
    tracker.track(request.question, ai_resp.get("topics", []))
    
    return QuestionResponse(
        answer=ai_resp.get("answer", "No answer generated."),
        examples=ai_resp.get("examples", []),
        topics=ai_resp.get("topics", []),
        confidence=ai_resp.get("confidence", 0.0),
        retrieved_context=docs
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)
