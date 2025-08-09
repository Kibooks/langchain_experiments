#################################################################################################################################################
# This tool uses the csv agent defined in services.csv_manager to answer the user question using the information in the csv document. 

from langchain_openai import ChatOpenAI

from typing import Optional
import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from langchain.tools import StructuredTool
from services.data_models.conversation_data import ConversationData
from tools.utils.utils import search_document
from tools.custom_arguments.csv_search_input import CSVSearchInput
import tools.tool_manager.configurations.configurations as conf


# This class contains the function that defines the tool, and we put it into a class so that the conversation data can be included in the tool
class CSVSearchManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        
    def csv_search_tool(self, name: str, question: str):
        """answer the user question using the related csv document as context"""

        # We use the search_document function defined in the tool_manager.utils.utils file to get the index of the document in the store and fetch the required data
        ind = search_document(conversation_data=self.conversation_data, name=name, type="csv")
        
        # the csv agent is specified for analysing csv
        csv_agent = self.conversation_data.csv_store[ind].csv_agent
        
        return csv_agent.invoke(conf.CSV_PROMPT_PREFIX + question + conf.CSV_PROMPT_SUFFIX)

# This function sets up the tool in structured tool format, and it can be called in the main tool file to make the code flow neater
def csv_search_setup(conversation_data: ConversationData) -> Optional[any]:
    
    if not (conversation_data.csv_store):
        return None
    
    # We show the list of documents available dynamically in the description so that the llm can acknowledge the present documents and choose the tools more accurately
    csv_search_tool = StructuredTool.from_function(
        func=anchor_to_csv_search_manager(conversation_data=conversation_data),
        name="CSVSearch",
        description=f"""Answers the user question using the related csv file stored as context.
        Only use it when the user query is related to the name of the csv files present in the list below.
        The list of csv documents you have available are:\n 
        CSV files: {", ".join([item.name for item in conversation_data.csv_store])}""",
        args_schema=CSVSearchInput
        )
    
    return csv_search_tool

# This function instantiates an object of the manager class and returns the tool function. This is used to define the structured tool in the function above.
def anchor_to_csv_search_manager(conversation_data):
    csv_search_manager = CSVSearchManager(conversation_data=conversation_data)    
    return csv_search_manager.csv_search_tool