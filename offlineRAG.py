import os
import fitz  # PyMuPDF
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from llama_cpp import Llama

class OfflineRAG:
    """
    A class to create an offline Retrieval-Augmented Generation system
    using local models for embeddings and language generation.
    """

    def __init__(self, model_path, model_type=None, db_directory="vector_db"):
        """
        Initializes the OfflineRAG system.

        Args:
            model_path (str): The local path to the GGUF formatted LLM file.
            model_type (str, optional): The type of the model (not used with llama-cpp-python).
            db_directory (str): The directory to store the vector database and text chunks.
        """
        print("Initializing Offline RAG system...")

        # --- Configuration ---
        self.DB_DIRECTORY = db_directory
        self.FAISS_INDEX_PATH = os.path.join(self.DB_DIRECTORY, "faiss_index.idx")
        self.TEXT_CHUNKS_PATH = os.path.join(self.DB_DIRECTORY, "text_chunks.npy")
        
        # Ensure the database directory exists
        os.makedirs(self.DB_DIRECTORY, exist_ok=True)

        # --- Model Initialization ---
        # 1. Embedding Model: Small, fast, and efficient for creating vector representations of text.
        print("Loading embedding model (all-MiniLM-L6-v2)...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        # 2. Language Model: Using llama-cpp-python for efficient CPU-based inference with GGUF models.
        print(f"Loading LLM from path: {model_path}...")
        try:
            self.llm = Llama(
                model_path=model_path,
                # Set n_gpu_layers to 0 to force CPU usage and prevent potential conflicts.
                n_gpu_layers=0,
                n_ctx=2048,  # Phi-2 max context is 2048
                verbose=False  # Set to True for debugging
            )
        except Exception as e:
            print(f"Error loading LLM: {e}")
            print("Please ensure you have downloaded the model file and provided the correct path.")
            print("If the error persists, the model file might be corrupted or incompatible.")
            raise

        # --- Text Processing ---
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150,
            length_function=len,
        )

        # --- Vector Database Initialization ---
        self.text_chunks = []
        self._load_database()

    def _load_database(self):
        """Loads the vector index and text chunks from disk if they exist."""
        if os.path.exists(self.FAISS_INDEX_PATH) and os.path.exists(self.TEXT_CHUNKS_PATH):
            print("Loading existing vector database from disk...")
            self.faiss_index = faiss.read_index(self.FAISS_INDEX_PATH)
            self.text_chunks = list(np.load(self.TEXT_CHUNKS_PATH, allow_pickle=True))
            # Check if old format (strings), convert to new format (dicts)
            if self.text_chunks and isinstance(self.text_chunks[0], str):
                print("Converting old text chunks format to include metadata...")
                self.text_chunks = [{'text': t, 'page': 'Unknown', 'pdf': 'Unknown'} for t in self.text_chunks]
                # Save the updated format
                self._save_database()
            print(f"Database loaded successfully with {len(self.text_chunks)} text chunks.")
        else:
            print("No existing database found. Initializing a new one.")
            # Using IndexFlatL2 for simple L2 (Euclidean) distance search.
            self.faiss_index = faiss.IndexFlatL2(self.embedding_dim)
            self.text_chunks = []

    def _save_database(self):
        """Saves the vector index and text chunks to disk."""
        print(f"Saving database to {self.DB_DIRECTORY}...")
        faiss.write_index(self.faiss_index, self.FAISS_INDEX_PATH)
        np.save(self.TEXT_CHUNKS_PATH, np.array(self.text_chunks, dtype=object))
        print("Database saved successfully.")

    def update(self, pdf_file_path: str):
        """
        Parses a PDF file, splits it into chunks, creates embeddings,
        and updates the vector database.

        Args:
            pdf_file_path (str): The location of the PDF file.
        """
        if not os.path.exists(pdf_file_path):
            print(f"Error: File not found at {pdf_file_path}")
            return

        print(f"Processing and updating database with: {os.path.basename(pdf_file_path)}...")
        try:
            # 1. Extract text from PDF per page
            doc = fitz.open(pdf_file_path)
            pdf_name = os.path.basename(pdf_file_path)
            page_texts = []
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text()
                if text.strip():
                    page_texts.append((text, page_num, pdf_name))
            doc.close()

            if not page_texts:
                print("Warning: No text could be extracted from the PDF.")
                return

            # 2. Split text into manageable chunks with metadata
            new_chunks = []
            for page_text, page_num, pdf_name in page_texts:
                chunks = self.text_splitter.split_text(page_text)
                for chunk in chunks:
                    new_chunks.append({'text': chunk, 'page': page_num, 'pdf': pdf_name})
            print(f"PDF split into {len(new_chunks)} chunks.")

            # 3. Generate embeddings for the new chunks
            print("Generating embeddings for new chunks...")
            chunk_texts = [c['text'] for c in new_chunks]
            new_embeddings = self.embedding_model.encode(chunk_texts, convert_to_tensor=False)
            
            # Ensure embeddings are in a format FAISS can use (float32 numpy array)
            new_embeddings = np.array(new_embeddings, dtype='float32')

            # 4. Add new embeddings and chunks to the database
            self.faiss_index.add(new_embeddings)
            self.text_chunks.extend(new_chunks)
            
            # 5. Save the updated database to disk
            self._save_database()
            print(f"Database updated successfully. Total chunks: {len(self.text_chunks)}")

        except Exception as e:
            print(f"An error occurred during the update process: {e}")
    
    def update_all_from_directory(self, directory_path: str):
        """
        Updates the database with all PDF files found in the specified directory.

        Args:
            directory_path (str): The path to the directory containing PDF files.
        """
        if not os.path.exists(directory_path):
            print(f"Error: Directory not found at {directory_path}")
            return

        pdf_files = [f for f in os.listdir(directory_path) if f.lower().endswith('.pdf')]
        if not pdf_files:
            print("No PDF files found in the specified directory.")
            return

        for pdf_file in pdf_files:
            pdf_path = os.path.join(directory_path, pdf_file)
            self.update(pdf_path)

    def _retrieve_context(self, question: str, top_k: int = 5) -> tuple[str, list[dict]]:
        """
        Retrieves the most relevant text chunks from the database based on the question.
        Returns the context string and a list of sources.
        """
        print(f"Retrieving context for question: '{question}'")
        # Generate embedding for the user's question
        question_embedding = self.embedding_model.encode([question], convert_to_tensor=False)
        question_embedding = np.array(question_embedding, dtype='float32')

        # Search the FAISS index for the top_k most similar chunks
        distances, indices = self.faiss_index.search(question_embedding, top_k)
        
        # Get the actual text chunks using the returned indices
        retrieved_chunks = [self.text_chunks[i] for i in indices[0]]
        
        # Combine the chunks into a single context string
        context = "\n\n---\n\n".join([c['text'] for c in retrieved_chunks])
        
        # Collect sources
        sources = [{'page': c['page'], 'pdf': c['pdf']} for c in retrieved_chunks]
        
        print('_'*50)
        print("Retrieved context:")
        print(context)
        print('_'*50)
        print("Context retrieved successfully.")
        return context, sources

    def query(self, question: str):
        """
        Takes a user's question, retrieves relevant context from the database,
        and uses the LLM to generate an answer.

        Args:
            question (str): The user's question.
        """
        if self.faiss_index.ntotal == 0:
            print("The database is empty. Please use the 'update' function to add PDF files first.")
            return

        # 1. Retrieve relevant context
        context, sources = self._retrieve_context(question)

        # 2. Construct a prompt for the LLM using Phi-2's instruct format
        prompt = f"""Instruct: Use the following pieces of context to answer the question at the end.
If you don't know the answer from the context provided, just say that you don't know.
Do not try to make up an answer. Keep the answer concise and relevant.

Context:
{context}

Question: {question}

Output:"""
        
        print("Generating answer with LLM...")
        # 3. Get the answer from the LLM
        try:
            response = self.llm(
                prompt,
                max_tokens=512,
                temperature=0.2,
                stop=["\nQuestion:", "\nOutput:"]  # Stop at new questions or outputs
            )
            answer = response['choices'][0]['text'].strip()
            print("\n--- Answer ---")
            print(answer)
            print("--------------")
            print("\n--- Sources ---")
            for i, src in enumerate(sources, 1):
                print(f"{i}. Page {src['page']} in {src['pdf']}")
            print("----------------\n")
        except Exception as e:
            print(f"An error occurred during LLM inference: {e}")


if __name__ == '__main__':
    # --- IMPORTANT SETUP ---
    # 1. Download a GGUF model file. For this example, we recommend Phi-2.
    #    Go to: https://huggingface.co/TheBloke/phi-2-GGUF/blob/main/phi-2.Q4_K_M.gguf
    #    Click the "download" button and save it to a known location on your computer.
    #
    # 2. Update the `LOCAL_LLM_PATH` variable below with the full path to the downloaded file.
    
    # --- !! CHANGE THIS PATH !! ---
    # Example for Windows: LOCAL_LLM_PATH = "C:\\Users\\YourUser\\models\\phi-2.Q4_K_M.gguf"
    # Example for Mac/Linux: LOCAL_LLM_PATH = "/home/youruser/models/phi-2.Q4_K_M.gguf"
    LOCAL_LLM_PATH = "/home/hunter/Documents/project RAG/phi-2.Q4_K_M.gguf" 

    if not os.path.exists(LOCAL_LLM_PATH):
        print("="*50)
        print("ERROR: LLM Model file not found!")
        print(f"Please download the model and update the 'LOCAL_LLM_PATH' variable in the script.")
        print("You can download a suitable model from: https://huggingface.co/TheBloke/phi-2-GGUF")
        print("="*50)
    else:
        # Initialize the RAG system
        # We now use llama-cpp-python which auto-detects the model type.
        rag_system = OfflineRAG(model_path=LOCAL_LLM_PATH)

        # --- HOW TO USE ---

        # 1. UPDATE THE DATABASE WITH A PDF
        # Create a dummy PDF for testing if you don't have one.
        # rag_system.update("path/to/your/document.pdf")
        
        # 2. ASK QUESTIONS
        # Once the database is updated, you can start asking questions.
        # The system will use the information from the PDF(s) you've added.
        print("\nWelcome to the Offline RAG system. Type 'exit' to quit.")


        while True:
            user_input = input("Ask a question > ")
            if user_input.lower() == 'exit':
                break
            # You can also have a command to update the db
            elif user_input.lower().startswith("update "):
                pdf_path = user_input.split(" ", 1)[1]
                rag_system.update(pdf_path.strip())
            elif user_input.lower().startswith("update_dir "):
                dir_path = user_input.split(" ", 1)[1]
                rag_system.update_all_from_directory(dir_path.strip())
            else:
                rag_system.query(user_input)

