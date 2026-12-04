import os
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

MAX_FILES = 5
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encode_kwargs={"batch_size": 64}
    )


def build_vectorstore(file_paths: list[str], embeddings=None):
    if not file_paths:
        raise ValueError("Please upload at least one PDF file.")
    if len(file_paths) > MAX_FILES:
        raise ValueError(f"Maximum {MAX_FILES} PDFs allowed at once.")

    if embeddings is None:
        embeddings = get_embeddings()

    all_docs = []
    for path in file_paths:
        try:
            loader = PyPDFLoader(path)
            pages = loader.load()
            for page in pages:
                page.metadata["source"] = os.path.basename(path)
            all_docs.extend(pages)
        except Exception as e:
            raise ValueError(f"Could not read '{os.path.basename(path)}': {e}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    chunks = splitter.split_documents(all_docs)

    if not chunks:
        raise ValueError("No readable text found. Scanned or image-only PDFs are not supported.")

    return Chroma.from_documents(documents=chunks, embedding=embeddings)


def get_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 12, "lambda_mult": 0.5}
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful document assistant. Respond briefly to greetings. "
            "For all other questions, answer strictly using ONLY the provided context and cite "
            "the Source file name and Page number. If the answer is not in the context, reply exactly: "
            "'This information is not in the documents you provided.'"
        ),
        ("human", "Context:\n{context}\n\nQuestion:\n{question}")
    ])

    def format_docs(docs):
        return "\n\n---\n\n".join(
            f"Source: {doc.metadata.get('source', 'Unknown')} | Page: {doc.metadata.get('page', 0) + 1}\n{doc.page_content}"
            for doc in docs
        )

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )