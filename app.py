import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load API key
load_dotenv(dotenv_path=".env")

# Check key is loading (delete this line after testing)
groq_key = os.getenv("GROQ_API_KEY")

st.title("📄 DocuMind - AI Document Q&A")

# Show key status (delete this after testing)
if groq_key:
    st.success(f"✅ Key loaded: {groq_key[:8]}...")
else:
    st.error("❌ Key NOT loaded - check your .env file!")
    st.stop()

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        temp_path = tmp_file.name

    with st.spinner("Processing your document..."):

        # Load PDF
        loader = PyPDFLoader(temp_path)
        documents = loader.load()

        # Split into chunks
        splitter = CharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        docs = splitter.split_documents(documents)

        # Free embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        # Vector store
        vectorstore = FAISS.from_documents(docs, embeddings)
        retriever = vectorstore.as_retriever()

        # Groq LLM
        llm = ChatGroq(
            groq_api_key=groq_key,
            model_name="llama-3.1-8b-instant"
        )

        # Prompt template
        prompt = PromptTemplate.from_template("""
Use the following context to answer the question.
If you don't know the answer, say "I don't know".

Context: {context}
Question: {question}
Answer:""")

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        # Build chain
        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )

    st.success("✅ PDF Processed Successfully!")

    user_question = st.text_input("Ask a question about your PDF:")

    if user_question:
        with st.spinner("Thinking..."):
            response = chain.invoke(user_question)
            st.write("### Answer:")
            st.write(response)

    os.unlink(temp_path)