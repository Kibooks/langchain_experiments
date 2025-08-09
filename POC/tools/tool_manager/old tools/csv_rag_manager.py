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
from tools.tool_manager.call_csv_manager import CallCSVManager
from tools.custom_arguments.rag_input import RAGInput

class CSVRAGManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
        self.prompt_manager = PromptManager()
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.call_csv_manager = CallCSVManager(conversation_data=conversation_data)
    
    def csv_rag_tool(self, name: str, question: str):
        """Answers the user query based on the information from the csv document stored in the system"""
        document_content = Document(page_content=self.call_csv_manager.call_csv(name), metadata={})
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        splits = text_splitter.split_documents([document_content])
        vectorstore = Chroma.from_documents(documents=splits, embedding=OpenAIEmbeddings())

        # Retrieve and generate using the relevant snippets of the blog.
        retriever = vectorstore.as_retriever()
        prompt = hub.pull("rlm/rag-prompt")

        rag_chain = self.prompt_manager.create_rag_chain(prompt=prompt, llm=self.llm, retriever=retriever)
        
        return rag_chain.invoke(question)
    
def csv_rag_setup(conversation_data: ConversationData) -> Optional[any]:
    
    if not len(conversation_data.csv_store):
        return None
    
    csv_rag_tool = StructuredTool.from_function(
        func=anchor_to_csv_rag_manager(conversation_data=conversation_data),
        name="CSVRAG",
        description=f"""Answers the user query based on the information from the csv file stored in the system. The list of csv documents you have available are: {", ".join([item["name"] for item in conversation_data.csv_store])}""",
        args_schema=RAGInput
    )
    
    return csv_rag_tool


def anchor_to_csv_rag_manager(conversation_data):
    csv_rag_manager = CSVRAGManager(conversation_data=conversation_data)    
    return csv_rag_manager.csv_rag_tool