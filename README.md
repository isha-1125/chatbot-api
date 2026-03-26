# Chatbot API

A simple **FastAPI-based chatbot API** that uses **Hugging Face Transformers** models for text generation.  
It allows sending a message via POST request and getting an AI-generated response.

## Features
- FastAPI backend with `/chat` endpoint.
- Uses pre-trained transformer models (GPT-2 or FLAN-T5).
- Easy to run locally or deploy on cloud.
- `.gitignore` ensures `venv` and cache files are not uploaded.

## Installation
```bash
git clone https://github.com/isha-1125/chatbot-api.git
cd chatbot-api
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
