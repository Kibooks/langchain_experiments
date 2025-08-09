from langchain_openai import ChatOpenAI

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
from tools.custom_arguments.summary_input import SummaryInput

class DocumentSummaryManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
        self.prompt_manager = PromptManager()
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.call_document_manager = CallDocumentManager(conversation_data=conversation_data)
        self.system_prompt = "Create a summary of the given text below"
        self.human_prompt = "{text}"
        self.summary_chain = self.prompt_manager.create_llm_chain(system=self.system_prompt, human=self.human_prompt, model="openai", llm=self.llm)
    
    def document_summary_tool(self, name: str):
        """creates a summary of the chosen text document"""
        document_content = self.call_document_manager.call_document(name)
        
        return self.summary_chain.invoke({"text": document_content})
    
def document_summary_setup(conversation_data: ConversationData) -> Optional[any]:
    
    if not len(conversation_data.document_store):
        return None
    
    document_summary_tool = StructuredTool.from_function(
        func=anchor_to_document_summary_manager(conversation_data=conversation_data),
        name="DocumentSummary",
        description=f"""creates a summary of the chosen text document. The list of document you have available are: {", ".join([item["name"] for item in conversation_data.document_store])}""",
        args_schema=SummaryInput
        )
    
    return document_summary_tool


def anchor_to_document_summary_manager(conversation_data):
    document_summary_manager = DocumentSummaryManager(conversation_data=conversation_data)    
    return document_summary_manager.document_summary_tool