#################################################################################################################################################
# This file manages the tool that calls a csv file from the local store by extracting the name of the document from the user query
from utils.utils import cosine_similarity
from langchain.embeddings import OpenAIEmbeddings

from typing import Optional, Any
import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from langchain.tools import StructuredTool
from services.data_models.conversation_data import ConversationData
from tools.custom_arguments.call_input import CallInput
from tools.utils.utils import search_document

# This class contains the function that defines the tool, and we put it into a class so that the conversation data can be included in the tool
class CallCSVManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
    
    # In this function we first extract the document name from the user query, and then perform a embedding similarity search between the extracted name and the names of the csv documents
    # present in the store to find the most related document to the user query. Then we return the string of the document content.
    def call_csv(self, name: str) -> Any:
        """Return the text document that is asked for in the user query"""
        
        # We use the search_document function defined in the tool_manager.utils.utils file to get the index of the document in the store and fetch the required data
        ind = search_document(conversation_data=self.conversation_data, name=name, type="csv")
        
        return self.conversation_data.csv_store[ind].content
    
    
# This function sets up the tool in structured tool format, and it can be called in the main tool file to make the code flow neater
def call_csv_setup(conversation_data) -> Optional[any]:
    
    # We only define the tool when there are csv files in the local store.
    if not len(conversation_data.csv_store):
        return None
    
    # We show the list of documents available dynamically in the description so that the llm can acknowledge the present documents and choose the tools more accurately
    call_csv_tool = StructuredTool.from_function(
        func=anchor_to_call_csv_manager(conversation_data=conversation_data),
        name="CallCSV",
        description = f"""Return the csv document that is asked for in the user query, the list of csv document you have available are: {", ".join([item.name for item in conversation_data.csv_store])}""",
        args_schema=CallInput
    )
    
    return call_csv_tool

# This function instantiates an object of the manager class and returns the tool function. This is used to define the structured tool in the function above.
def anchor_to_call_csv_manager(conversation_data):
    call_document_manager = CallCSVManager(conversation_data=conversation_data)    
    return call_document_manager.call_csv