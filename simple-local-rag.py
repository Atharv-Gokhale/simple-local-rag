from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA


# Step 1: Load and split PDF
loader = PyPDFLoader("your-PDF.pdf") # Edit the PDF path as needed
documents = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(documents)

# Step 2: Embed chunks
embedding = OllamaEmbeddings(model="nomic-embed-text")

# Step 3: Store in ChromaDB
db = Chroma.from_documents(docs, embedding, persist_directory="./chroma_db")

# Step 4: Set up retriever
retriever = db.as_retriever(search_kwargs={"k": 5})

# Step 5: Use Ollama model for generation
llm = OllamaLLM(model="mistral")  # Or other LLM that you have installed

qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)

# Step 6: Ask questions
while True:
    query = input("\nAsk a question (or type 'exit'): ")
    if query.lower() == "exit":
        break
    result = qa_chain.invoke({"query": query})
    print("\nAnswer:", result["result"])