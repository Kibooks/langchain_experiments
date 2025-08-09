#################################################################################################################################################
# This tool generates a summary of the document chosen by the user.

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
from tools.custom_arguments.summary_input import SummaryInput
from tools.utils.utils import search_document

# This class contains the function that defines the tool, and we put it into a class so that the conversation data can be included in the tool
class SummaryManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
        self.prompt_manager = PromptManager()
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.system_prompt = "Create a summary of the given text below"
        self.human_prompt = "{text}"
        self.summary_chain = self.prompt_manager.create_llm_chain(system=self.system_prompt, human=self.human_prompt, model="openai", llm=self.llm) # A chain specifically for generating summaries
    
    # We have a type parameter to choose between the csv and the text document stores
    def summary_tool(self, type: int, name: str):
        """creates a summary of the chosen text document"""
        if type == 1:
            ind = search_document(conversation_data=self.conversation_data, name=name, type="csv")
            document_content = self.conversation_data.csv_store[ind].content
        elif type == 2:
            ind = search_document(conversation_data=self.conversation_data, name=name, type="text")
            document_content = self.conversation_data.document_store[ind].content
            
        return self.summary_chain.invoke({"text": document_content})

# This function sets up the tool in structured tool format, and it can be called in the main tool file to make the code flow neater
def summary_setup(conversation_data: ConversationData) -> Optional[any]:
    
    if not len(conversation_data.document_store) or not (conversation_data.csv_store):
        return None
    
    # We show the list of documents available dynamically in the description so that the llm can acknowledge the present documents and choose the tools more accurately
    summary_tool = StructuredTool.from_function(
        func=anchor_to_summary_manager(conversation_data=conversation_data),
        name="Summary",
        description=f"""creates a summary of the chosen document. There are two types of files in the store: csv documents and text documents.
        Determine the document type, and choose document from the list to retrieve and use for question answering. The list of documents you have available are:\n 
        CSV files: {", ".join([item.name for item in conversation_data.csv_store])}
        Text files: {", ".join([item.name for item in conversation_data.document_store])}""",
        args_schema=SummaryInput
        )
    
    return summary_tool

# This function instantiates an object of the manager class and returns the tool function. This is used to define the structured tool in the function above.
def anchor_to_summary_manager(conversation_data):
    summary_manager = SummaryManager(conversation_data=conversation_data)    
    return summary_manager.summary_tool