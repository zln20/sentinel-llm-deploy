# main.py

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langgraph_pipeline import evaluate_text

app = FastAPI()

# Allow Streamlit frontend to call this backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # change to specific origin in prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class InputText(BaseModel):
    text: str

@app.post("/evaluate")
async def evaluate(input_text: InputText):
    result = await evaluate_text(input_text.text)
    return {
        "text": result.get("text", "N/A"),
        "hallucination_score": result.get("hallucination_score", "N/A"),
        "summary": result.get("summary", "N/A"),
        "tone": result.get("tone", "N/A")
    }
