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

query1 = "Who replaced Cliff Burton in Metallica?"
query_answer = library.similarity_search(query1)

print(query_answer[0].page_content)
print(query_answer[1].page_content)

# Similarity search with scores (lower score = closer match)
docs_and_scores = library.similarity_search_with_score(query1)
print(docs_and_scores[0])
print(docs_and_scores[1])
print(docs_and_scores[2])


retriever = library.as_retriever()
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")

qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever
)

retriever_query = "What Metallica album do fans hate the most?"
results = qa.invoke(retriever_query)
print(results)


# Save the index locally
library.save_local("faiss_index_metallica")

# Load the saved index later
metallica_saved = FAISS.load_local(
    "faiss_index_metallica",
    embeddings,
    allow_dangerous_deserialization=True
)

# Use the loaded index as a retriever
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=metallica_saved.as_retriever()
)

results = qa.invoke(retriever_query)
print(results)