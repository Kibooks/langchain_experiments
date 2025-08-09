#################################################################################################################################################
# This files manages the tool that calls a text document from the local store with the name of the document extracted from the user query
from utils.utils import cosine_similarity
from langchain.embeddings import OpenAIEmbeddings

from typing import Optional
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
class CallDocumentManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
    
    # This function has the same functionality as the one in call csv manager. The only thing that is different is that we search for the text documents instead
    def call_document(self, name: str) -> str:
        """Return the text document that is asked for in the user query"""
        
        # We use the search_document function defined in the tool_manager.utils.utils file to get the index of the document in the store and fetch the required data
        ind = search_document(conversation_data=self.conversation_data, name=name, type="text")
        
        return self.conversation_data.csv_store[ind].content
    
# This function sets up the tool in structured tool format, and it can be called in the main tool file to make the code flow neater
def call_document_setup(conversation_data: ConversationData) -> Optional[any]:
    
    # We only define the tool when there are text documents in store
    if not len(conversation_data.document_store):
        return None
    
    # We show the list of documents available dynamically in the description so that the llm can acknowledge the present documents and choose the tools more accurately
    call_document_tool = StructuredTool.from_function(
        func=anchor_to_call_document_manager(conversation_data=conversation_data),
        name="CallDocument",
        description = f"""Return the text document that is asked for in the user query, the list of document you have available are: {", ".join([item.name for item in conversation_data.document_store])}""",
        args_schema=CallInput
        # description="""Return the text document that is asked for in the user query"""
    )
    
    return call_document_tool

# This function instantiates an object of the manager class and returns the tool function. This is used to define the structured tool in the function above.
def anchor_to_call_document_manager(conversation_data):
    call_document_manager = CallDocumentManager(conversation_data=conversation_data)    
    return call_document_manager.call_document