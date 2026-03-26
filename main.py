from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

app = FastAPI(title="Chatbot API", description="Lightweight ML chatbot", version="1.0")

# ----------------------------
# Model selection (lightweight)
# ----------------------------
MODEL_NAME = "google/flan-t5-small"

# Load tokenizer and model
# first run will download the model (~220MB)
# subsequent runs will use cached files -> no extra data
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# ----------------------------
# Request schema
# ----------------------------
class ChatRequest(BaseModel):
    message: str

# ----------------------------
# Routes
# ----------------------------
@app.get("/")
def home():
    return {"message": "Chatbot API is running"}

@app.post("/chat")
def chat(req: ChatRequest):
    # Instruction prompt
    prompt = f"Explain machine learning in simple words: {req.message}"

    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt")

    # Generate response
    outputs = model.generate(
        **inputs,
        max_length=150,
        do_sample=True,
        top_p=0.9,
        repetition_penalty=2.0
    )

    bot_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return {
        "user_input": req.message,
        "bot_response": bot_text
    }