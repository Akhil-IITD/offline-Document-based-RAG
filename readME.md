Offline RAG with Small Local LLMs

This project provides a complete, self-contained Python script for running a Retrieval-Augmented Generation (RAG) system entirely on your local machine. It allows you to ingest information from PDF documents and ask questions about their content using a small, efficient language model. No internet connection or API keys are required after the initial setup.
How It Works: The Architecture

The system is built on a few key components that work together:

    PDF Parser (PyMuPDF): This library efficiently extracts all text content from your PDF files.

    Text Splitter (langchain_text_splitters): Documents often contain too much text to fit into a model's context window. The text splitter breaks the extracted text into smaller, overlapping chunks. This ensures that semantic context is not lost at the boundaries of chunks.

    Embedding Model (sentence-transformers): We use a small but powerful model (all-MiniLM-L6-v2) to convert the text chunks into numerical vectors (embeddings). These vectors capture the semantic meaning of the text. Sentences with similar meanings will have vectors that are "close" to each other in mathematical space.

    Vector Database (FAISS): FAISS (Facebook AI Similarity Search) is a library for incredibly fast similarity searching. We store all the vectors from our text chunks in a FAISS index. When you ask a question, we convert it into a vector and use FAISS to quickly find the text chunks with the most similar vectors.

    Local LLM (ctransformers + GGUF Model): This is the "brain" of the operation. We use the ctransformers library to run a quantized language model (in GGUF format) efficiently on a standard CPU. The model receives the user's question along with the relevant text chunks (the "context") retrieved from the vector database. It then generates a natural language answer based only on the information provided in that context.

Setup Instructions
Step 1: Install Dependencies

First, you need to install all the required Python libraries. You can do this easily using the requirements.txt file.

Open your terminal or command prompt and run:

pip install -r requirements.txt

Step 2: Download the Language Model

This system requires a local language model in the GGUF format. GGUF is a file format designed for running LLMs efficiently on consumer hardware.

For this guide, we recommend Phi-2, which offers a great balance of size and performance.

    Go to the download page: TheBloke/phi-2-GGUF

    Find the recommended file: Look for a file like phi-2.Q4_K_M.gguf. The "Q4_K_M" version provides a good mix of quality and performance.

    Download the file and save it somewhere on your computer (e.g., a models folder in your user directory). The file will be around 1.6 GB.

Step 3: Configure the Script

Open the offline_rag.py script in a text editor. Find the following section near the bottom of the file:

# --- !! CHANGE THIS PATH !! ---
# Example for Windows: LOCAL_LLM_PATH = "C:\\Users\\YourUser\\models\\phi-2.Q4_K_M.gguf"
# Example for Mac/Linux: LOCAL_LLM_PATH = "/home/youruser/models/phi-2.Q4_K_M.gguf"
LOCAL_LLM_PATH = "path/to/your/downloaded/phi-2.Q4_K_M.gguf" 

You must change the value of LOCAL_LLM_PATH to the exact location where you saved the .gguf model file.
How to Run the System

Once the setup is complete, you can run the script from your terminal:

python offline_rag.py

The script will start an interactive command-line interface.

    Update the Database: To add a PDF to the system's knowledge base, use the update command followed by the file path.

    Ask a question > update /path/to/my-document.pdf

    The script will process the PDF and save the knowledge to a new vector_db folder in the same directory. This only needs to be done once per document.

    Ask Questions: Once a document has been processed, you can ask questions about its content.

    Ask a question > What is the main conclusion of the report?

    The system will find the relevant information from the PDF and generate an answer.

    Exit: To stop the program, simply type exit.

    Ask a question > exit
