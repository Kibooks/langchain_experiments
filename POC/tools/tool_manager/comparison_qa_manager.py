#################################################################################################################################################
# This file manages the tool that answers a questions that involve two documents. It takes in the summary of both documents as context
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
from tools.custom_arguments.comparison_input import ComparisonInput

# This class contains the function that defines the tool, and we put it into a class so that the conversation data can be included in the tool
# In 
class ComparisonQAManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
        self.prompt_manager = PromptManager()
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.summary_manager = SummaryManager(conversation_data=conversation_data)
        self.model = "openai"
        self.system_prompt = "You are an intelligence assistant that is expert in answering question with given context."
        self.human_prompt = """Answer the question with the given summaries of two documents.\nQuestion: {question}\nDocument 1: {summary_1}\nDocument 2: {summary_2}"""
        self.comparison_qa_chain = self.prompt_manager.create_llm_chain(system=self.system_prompt, human=self.human_prompt, model="openai", llm=self.llm)
    
    def comparison_qa_tool(self, type_1: int, name_1: str, type_2: int, name_2: str, question: str):
        """Answers the user query based on the information from the csv document stored in the system"""
        
        # We use the summary tool function to generate the summaries of the two documents
        summary_1 = self.summary_manager.summary_tool(type=type_1, name=name_1)
        summary_2 = self.summary_manager.summary_tool(type=type_2, name=name_2)
        
        return self.comparison_qa_chain.invoke({"question": question, "summary_1": summary_1, "summary_2": summary_2})

# This function sets up the tool in structured tool format, and it can be called in the main tool file to make the code flow neater
def comparison_qa_setup(conversation_data: ConversationData) -> Optional[any]:
    
    if not len(conversation_data.csv_store) or not (conversation_data.csv_store):
        return None
    
    # We show the list of documents available dynamically in the description so that the llm can acknowledge the present documents and choose the tools more accurately
    comparison_qa_tool = StructuredTool.from_function(
        func=anchor_to_comparison_qa_manager(conversation_data=conversation_data),
        name="ComparisonQA",
        description=f"""Answers the user query that requires knowledge of two documents stored in the system, such as a comparison between the information of two documents.
        This answers the query based on a summaries of the chosen documents. Use this tool when the question involves a comparison or other kind of relation between two documents.
        There are two types of files in the store: csv documents and text documents. Determine the document type, and choose document from the list to retrieve and use for question answering.
        The list of documents you have available are:\n 
        CSV files: {", ".join([item.name for item in conversation_data.csv_store])}
        Text files: {", ".join([item.name for item in conversation_data.document_store])}""",
        args_schema=ComparisonInput
    )
    
    return comparison_qa_tool

# This function instantiates an object of the manager class and returns the tool function. This is used to define the structured tool in the function above.
def anchor_to_comparison_qa_manager(conversation_data):
    summary_qa_manager = ComparisonQAManager(conversation_data=conversation_data)    
    return summary_qa_manager.comparison_qa_tool