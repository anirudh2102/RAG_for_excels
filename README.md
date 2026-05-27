# Local RAG for Excel Spreadsheets

This is a local Retrieval-Augmented Generation (RAG) setup specifically built to query and extract information from Excel files. Everything runs locally on your machine—no API keys required, and your data stays private.

I put this together to make it easier to search through complex Excel sheets (like failure mode analyses or action plans) using natural language instead of manually digging through rows and columns.

## Tech Stack
- **Embeddings:** `nomic-embed-text-v2-moe`
- **LLM:** Mistral 
- **Vector DB:** ChromaDB
- **Framework:** LangChain
- **LLM Runner:** Ollama

## Setup

1. Make sure you have [Ollama](https://ollama.com/) installed on your system.
2. Pull the required models via your terminal:
   ```bash
   ollama pull mistral
   ollama pull nomic-embed-text-v2-moe
   ```
3. Install the Python dependencies in your virtual environment:
   ```bash
   pip install -r requirements.txt
   ```
4. Create a folder named `data` in the root of the project and drop your `.xlsx` files in there. (The `data/` folder is gitignored to avoid leaking sensitive files).

## Usage

### 1. Build the Database
Before you can ask questions, you need to embed your Excel data into the vector database.
```bash
python populate_database.py
```
This reads the files in the `data` folder, chunks the text, and stores everything in a local Chroma vector database. If you add or update Excel files later, just run this script again to update the DB.

### 2. Query the Data
Once the database is populated, you can ask questions using the query script. Pass your question directly in the terminal:
```bash
python query_data.py "Write your query here"
```
The script will find the most relevant chunks from your spreadsheets, feed them to Mistral, and print out the answer along with the sources it used.
