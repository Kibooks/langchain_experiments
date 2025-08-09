#################################################################################################################################################
# This class manages the documents inside the conversation data. Includes initialisation and updates.

from services.data_models.document_data import DocumentData
from langchain.embeddings import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

class DocumentManager:
    
    def __init__(self):
        pass
    
    def initialise_document_store(self):
        return []
    
    def update_document_store(self, document_store, metadata, content):
        
        # When we get a new document, we split the content and create a vectorstore for the RAG process later on
        document_content = Document(page_content=content, metadata={})
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents([document_content])
        vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())
        
        # We instantiate a DocumentData object and stores it to the list
        name_embedding = OpenAIEmbeddings().embed_query(metadata["name"])
        data = DocumentData(name=metadata["name"], name_embedding=name_embedding, content=content, vectorstore=vectorstore)
        document_store.append(data)
        return document_store
    
    