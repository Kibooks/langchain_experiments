from utils.utils import cosine_similarity
from langchain.embeddings import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain import hub
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document

from typing import Optional
import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from langchain.tools import StructuredTool
from services.data_models.conversation_data import ConversationData
from services.prompt_manager import PromptManager
from tools.tool_manager.call_document_manager import CallDocumentManager
from tools.custom_arguments.rag_input import RAGInput

class DocumentRAGManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
        self.prompt_manager = PromptManager()
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.call_document_manager = CallDocumentManager(conversation_data=conversation_data)
    
    def document_rag_tool(self, name: str, question: str):
        """Answers the user query based on the information from the document stored in the system"""
        document_content = Document(page_content=self.call_document_manager.call_document(name), metadata={})
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents([document_content])
        vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())

        # Retrieve and generate using the relevant snippets of the blog.
        retriever = vectorstore.as_retriever()
        prompt = hub.pull("rlm/rag-prompt")

        rag_chain = self.prompt_manager.create_rag_chain(prompt=prompt, llm=self.llm, retriever=retriever)
        
        return rag_chain.invoke(question)
    
def document_rag_setup(conversation_data: ConversationData) -> Optional[any]:
    
    if not len(conversation_data.document_store):
        return None
    
    document_rag_tool = StructuredTool.from_function(
        func=anchor_to_document_rag_manager(conversation_data=conversation_data),
        name="DocumentRAG",
        description=f"""Answers the user query based on the information from the document stored in the system. The list of document you have available are: {", ".join([item["name"] for item in conversation_data.document_store])}""",
        args_schema=RAGInput
        )
    
    return document_rag_tool


def anchor_to_document_rag_manager(conversation_data):
    document_RAG_manager = DocumentRAGManager(conversation_data=conversation_data)    
    return document_RAG_manager.document_rag_tool