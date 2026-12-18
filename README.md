
# LearnMind AI

An Open-Source Self-Learning AI Assistant.

## About
LearnMind AI is an AI assistant with conversation memory, feedback collection, and performance evaluation.

## Features
- AI Chat
- Persistent Memory
- Feedback Collection
- Learning History
- Model Evaluation
- FastAPI Backend
- Hugging Face Integration
- SQLite Database

## Technology
- Python
- FastAPI
- Hugging Face
- SQLite
- HTTPX

## Project Files
- main.py
- memory.py
- learning.py
- evaluation.py
- requirements.txt
- .env.example
- .gitignore

## Installation
pip install -r requirements.txt

## Start Server
uvicorn main:app --host 0.0.0.0 --port 8000

## API Documentation
/docs

## Important
Memory and feedback are saved as records. They do not automatically train or modify the AI model.

Never upload your private API token to GitHub.

## Version
1.0.0 - Initial Development
