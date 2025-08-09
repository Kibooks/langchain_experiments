#################################################################################################################################################
# This tool answers the user question using the summary of a related document.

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
from tools.tool_manager.summary_manager import SummaryManager
from tools.custom_arguments.summary_qa_input import SummaryQAInput

# This class contains the function that defines the tool, and we put it into a class so that the conversation data can be included in the tool
class SummaryQAManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
        self.prompt_manager = PromptManager()
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.summary_manager = SummaryManager(conversation_data=conversation_data)
        self.model = "openai"
        self.system_prompt = "You are an intelligence assistant that is expert in answering question with given context."
        self.human_prompt = """Answer the question with the given summary of a document.\nQuestion: {question}\nSummary: {summary}"""
        self.summary_qa_chain = self.prompt_manager.create_llm_chain(system=self.system_prompt, human=self.human_prompt, model="openai", llm=self.llm)
    
    def summary_qa_tool(self, type: int, name: str, question: str):
        """Answers the user query based on the information from the csv document stored in the system"""
        
        # We generate a summary of the chosen document using the summary tool defined in the summary_manager.
        summary = self.summary_manager.summary_tool(type=type, name=name)
        
        return self.summary_qa_chain.invoke({"question": question, "summary": summary})

# This function sets up the tool in structured tool format, and it can be called in the main tool file to make the code flow neater
def summary_qa_setup(conversation_data: ConversationData) -> Optional[any]:
    
    if not len(conversation_data.csv_store) or not (conversation_data.csv_store):
        return None
    
    # We show the list of documents available dynamically in the description so that the llm can acknowledge the present documents and choose the tools more accurately
    summary_qa_tool = StructuredTool.from_function(
        func=anchor_to_summary_qa_manager(conversation_data=conversation_data),
        name="SummaryQA",
        description=f"""Answers the user query that requires knowledge of a document stored in the system. 
        This answers the query based on a summary of the chosen document.
        Consider using this tool first for answering most question, and only use the RAG tool when the question requires a highly specific detail from the document.
        There are two types of files in the store: csv documents and text documents. Determine the document type, and choose document from the list to retrieve and use for question answering.
        The list of documents you have available are:\n 
        CSV files: {", ".join([item.name for item in conversation_data.csv_store])}
        Text files: {", ".join([item.name for item in conversation_data.document_store])}""",
        args_schema=SummaryQAInput
    )
    
    return summary_qa_tool

# This function instantiates an object of the manager class and returns the tool function. This is used to define the structured tool in the function above.
def anchor_to_summary_qa_manager(conversation_data):
    summary_qa_manager = SummaryQAManager(conversation_data=conversation_data)    
    return summary_qa_manager.summary_qa_tool