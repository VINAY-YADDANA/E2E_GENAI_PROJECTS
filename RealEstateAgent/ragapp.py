from dotenv import load_dotenv
from uuid import uuid4
from langchain.chains import retrieval_qa
from langchain_community.document_loaders import UnstructuredURLLoader,WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from pathlib import Path
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_community.document_loaders import PyPDFLoader

load_dotenv()
#constant
CHUNK_SIZE=1000
EMBEDDING_MODEL="Alibaba-NLP/gte-base-en-v1.5"
VECTORSTORE_DIR=Path(__file__).parent/"resources/vectorstore"
COLLLECTION_NAME="real_estate"

llm=None
vector_store=None

def initialize_components():
    global llm, vector_store

    if llm is None:
        llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.9, max_tokens=500)

    if vector_store is None:
        ef = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"trust_remote_code": True},
        )
        vector_store = Chroma(
            collection_name=COLLLECTION_NAME,
            embedding_function=ef,
            persist_directory=VECTORSTORE_DIR,
        )

# def process_urls(urls):

#     """
#     This function is to scrap data from urls provided and store it in vector db
#     :param urls: input urls
#     :return
#     """
#     yield "Initilizing components......."
#     initialize_components()

#     # Reset existing collection contents before ingesting new data
#     yield "Initilizing Vector DB......."
#     vector_store.reset_collection()

    
#     # loaders=UnstructuredURLLoader(urls=urls)
#     loaders = WebBaseLoader(
#     web_paths=urls,
#     requests_kwargs={
#         "headers": {
#             "User-Agent": "Mozilla/5.0"
#         }
#     }
#     )
#     data=loaders.load()
    

#     text_splitters=RecursiveCharacterTextSplitter(
#         separators=["\n\n","\n","."," "],
#         chunk_size=CHUNK_SIZE
#     )

#     docs=text_splitters.split_documents(data)
#     uuids=[str(uuid4()) for _ in range(len(docs))]

#     yield "adding docs to Vector db......."
#     vector_store.add_documents(docs,ids=uuids)

#     yield "Done adding docs to Vector db......."

def process_documents(urls=None, pdf_paths=None):

    yield "Initializing components..."
    initialize_components()

    vector_store.reset_collection()

    all_docs = []

    # Load URLs
    if urls:
        loader = WebBaseLoader(
            web_paths=urls,
            requests_kwargs={"headers": {"User-Agent": "Mozilla/5.0"}}
        )
        all_docs.extend(loader.load())

    # Load PDFs
    if pdf_paths:
        for pdf in pdf_paths:
            loader = PyPDFLoader(pdf)
            all_docs.extend(loader.load())

    # Split documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        separators=["\n\n", "\n", ".", " "]
    )

    docs = splitter.split_documents(all_docs)

    ids = [str(uuid4()) for _ in docs]

    vector_store.add_documents(docs, ids=ids)

    yield "Documents processed successfully."




def generate_answer(query):
    initialize_components()

    # Retrieve the most relevant documents for citation.
    docs = vector_store.similarity_search(query, k=2)
    
    context = "\n\n".join([
    doc.page_content for doc in docs
    ])

    prompt = PromptTemplate(
        template=(
            "Use the following context to answer the question. "
            "If you don't know the answer, say so.\n\n"
            "Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        ),
        input_variables=["context", "query"],
    )

    chain = prompt | llm
    result = chain.invoke({"context": context, "query": query})

    if hasattr(result, "content"):
        answer = result.content
    else:
        answer = str(result)

    sources = [doc.metadata.get("source", "N/A") for doc in docs]
    return answer, sources


if __name__=="__main__":
    # urls=[
    #     "https://www.cnbc.com/2025/09/17/federal-reserve-cuts-interest-rates-heres-what-that-means-for-you.html",
    #     "https://www.cnbc.com/2024/12/21/how-the-federal-reserves-rate-policy-affects-mortgages.html"
    # ]


    # process_urls(urls)

    
    # results= vector_store.similarity_search(
    #     "30 year mortage rate",
    #     k=2
    # )

    #print(results)
    answer,sources=generate_answer("Tell me what was the 30 year fixed mortagage rate along with the date?")
    print(f"Answer:{answer}")
    print(f"Sources:{sources}")


    