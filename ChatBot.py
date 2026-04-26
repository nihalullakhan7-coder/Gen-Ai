import os
import sys
import requests
import pdfplumber
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains.retrieval_qa.base import RetrievalQA

# Load environment variables
load_dotenv()

# Download the Indian Penal Code document
IPC_URL = "https://www.mha.gov.in/sites/default/files/IPAct_1860.pdf"
IPC_FILE = "Indian_Penal_Code.pdf"


def download_pdf(url, filename):
    """Downloads the PDF file and verifies its integrity."""
    print("Downloading Indian Penal Code document...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(filename, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024):
                f.write(chunk)
        print("Download complete.")
    except requests.RequestException as e:
        print(f"Error downloading PDF: {e}")
        sys.exit(1)


if not os.path.exists(IPC_FILE):
    download_pdf(IPC_URL, IPC_FILE)


def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF file using pdfplumber."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join(
                [page.extract_text() for page in pdf.pages if page.extract_text()]
            )
        return text
    except Exception as e:
        print(f"Error extracting text: {e}")
        sys.exit(1)


print("Extracting text from the IPC document...")
ipc_text = extract_text_from_pdf(IPC_FILE)

# Ensure text is extracted
if not ipc_text:
    print("Error: Failed to extract text from the PDF. The file may be corrupted.")
    sys.exit(1)

# Split text into searchable chunks
print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
ipc_chunks = text_splitter.split_text(ipc_text)

# Check OpenAI API Key
if not os.getenv("OPENAI_API_KEY"):
    print("Error: OPENAI_API_KEY not found in .env file")
    sys.exit(1)

# Create FAISS vector store
print("Creating vector database...")
embeddings = OpenAIEmbeddings()
vector_store = FAISS.from_texts(ipc_chunks, embedding=embeddings)

# Load Chat Model
print("Loading chat model...")
chat_model = ChatOpenAI(model="gpt-4o-mini")

# Create retrieval-based QA system
print("Building QA chain...")
qa_chain = RetrievalQA.from_chain_type(
    llm=chat_model,
    retriever=vector_store.as_retriever(),
    chain_type="stuff"
)


def ipc_chatbot():
    print("\nIndian Penal Code Chatbot (Type 'exit' to stop)")
    while True:
        query = input("\nAsk about the Indian Penal Code: ").strip()
        if query.lower() == "exit":
            print("Exiting chatbot. Have a great day!")
            sys.exit(0)

        try:
            response = qa_chain.run(query)
            print("\nIPC Chatbot:", response)
        except Exception as e:
            print(f"\nError while generating response: {e}")


if __name__ == "__main__":
    ipc_chatbot()