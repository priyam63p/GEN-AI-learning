import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA

os.environ["GOOGLE_API_KEY"] = "your_gemini_api_key_here"


loader = TextLoader("metallica.txt")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=0,
    length_function=len
)
docs = text_splitter.split_documents(documents)

print(docs[0])
print(len(docs))



embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
library = FAISS.from_documents(docs, embeddings)