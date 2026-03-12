########################################################### Setup Guide ##########################################################

Environment Setup
Recommended Windows version:
Windows 11 or higher version
Recommended Python version:
Python 3.11+
----------------------------------------------------------------------------------------------------------------------------------
Create and activate a virtual environment.
python -m venv venv
venv\Scripts\activate
----------------------------------------------------------------------------------------------------------------------------------
Install Dependencies
pip install pdfplumber
pip install sentence-transformers
pip install faiss-cpu
pip install groq
pip install numpy
pip install tqdm
----------------------------------------------------------------------------------------------------------------------------------
API Key Configuration

Goto https://console.groq.com/
Set your Groq API key before running the program.
Example:
Create .env
GROQ_API_KEY="your_api_key_here"
----------------------------------------------------------------------------------------------------------------------------------
Input Files

PDF Document - sample_honeywell_report.pdf
Contains the document used for information retrieval.

Query File - queries.json 
contains the list of queries.
----------------------------------------------------------------------------------------------------------------------------------
Execute the script:
python rag.py

The system will,
1. Extract content from the PDF
2. Generate embeddings
3. Build the FAISS index
4. Process queries
5. Generate answers
