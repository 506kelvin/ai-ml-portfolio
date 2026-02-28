import os
from dotenv import load_dotenv

# --- FREE RAG IMPORTS (2026 VERSION) ---
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_groq import ChatGroq             # <--- THE FREE BRAIN
from langchain_huggingface import HuggingFaceEmbeddings # FREE LOCAL EMBEDDINGS
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

def run_total_free_rag():
    # 1. Load the Document
    if not os.path.exists("data/sample_document.txt"):
        print("Creating sample file...")
        os.makedirs("data", exist_ok=True)
        with open("data/sample_document.txt", "w") as f:
            f.write("Insurance policies provide financial protection. Health insurance covers medical expenses, surgeries, and prescriptions.")

    with open("data/sample_document.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

    # 2. Free Ingestion (Hugging Face)
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    docs = text_splitter.create_documents([raw_text])
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(docs, embeddings)
    retriever = vectorstore.as_retriever()

    # 3. Free LLM (Groq)
    # This replaces OpenAI. It uses the llama-3.3 model which is very smart.
    llm = ChatGroq(temperature=0, model_name="llama-3.3-70b-versatile")

    # 4. Create the Chain
    prompt = ChatPromptTemplate.from_messages([
    ("system",
     """You are a helpful AI assistant.
     Answer the question strictly using the provided context.
     If the answer is not in the context, say "I don't know based on the document."
     
     Context:
     {context}
     """),
    ("human", "{input}")
])

    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # 5. Run it
    print("\n--- 100% FREE RAG SYSTEM READY ---")
    query = input("\nAsk about your document: ")
    response = rag_chain.invoke({"input": query})
    print("\nAnswer:", response["answer"])

if __name__ == "__main__":
    run_total_free_rag()