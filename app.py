from dotenv import load_dotenv 
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# Load 
loader = PyPDFLoader("Documents/Deep Learning with Python Complete Course.pdf")
docs = loader.load()
# print(docs)
# print(len(docs))
# print(len(docs[0].page_content))
# print(docs[0])
print(vars(docs[0]))

# Splitting & chunking 
splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)
chunks = splitter.split_documents(docs)
print(splitter)
print(len(chunks))

# Embedding & VectorStore 
embedding = HuggingFaceEmbeddings(model_name="KeZZ08/mirror-memory-default-embedding-model")
vectorstore = Chroma.from_documents(
    documents = chunks,
    embedding = embedding, 
    persist_directory="./chroma_db"
    
)
print(vectorstore)


# Retrieval 

retriever = vectorstore.as_retriever(
    search_type = "mmr",
    search_kwargs = {
        "k":3,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)

# Prompt + Context 

prompt = ChatPromptTemplate.from_messages([
    ("system", "Give the output based on the context only. If it's not in the output just say: This information is not in the documents you provided "),
    ("human","Context:\n{context}\nQuestion:\n{question}")
    ])

format_docs = lambda docs : "\n\n".join([doc.page_content for doc in docs])

# LLM 

llm = ChatGroq(model="openai/gpt-oss-120b")

# Chains/ Runnables & StrOutParser

reg_chains = (
    {
        "context" : retriever | format_docs , 
        "question" : RunnablePassthrough()
    }
    | prompt | llm | StrOutputParser()
)

# Output
user = input("Ask what you want?")
result = reg_chains.invoke(user)
print(result)

