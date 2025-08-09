#################################################################################################################################################
# This tool performs RAG on the related document inside the store when the user asks a relevant question.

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
from tools.custom_arguments.rag_input import RAGInput
from tools.utils.utils import search_document

import configurations.configurations as conf

# This class contains the function that defines the tool, and we put it into a class so that the conversation data can be included in the tool
class RAGManager:
    def __init__(self, conversation_data: ConversationData):
        self.conversation_data = conversation_data
        self.prompt_manager = PromptManager()
        self.llm = ChatOpenAI(model="gpt-4o-mini")
        self.model = "openai"
    
    # Here we have an extra parameter called keywords as we want to do embedding analysis on only the important information in the user question 
    # to avoid distraction by the other useless words. We perform Name Entity Recognition (NER) in this way.
    def rag_tool(self, name: str, question: str, keywords: str):
        """Answers detailed user query asking for a specific value or term from 
        a document stored in the system. 
        Do not use it when the question needs a general overview or the entire document to answer."""
        
        # We use the search_document function defined in the tool_manager.utils.utils file to get the index of the document in the store and fetch the required data
        ind = search_document(conversation_data=self.conversation_data, name=name, type="text")
        
        # We get the vectorstore of the document and find the chunks related to the keywords in the user question. 
        vectorstore = self.conversation_data.document_store[ind].vectorstore
        context = vectorstore.similarity_search(keywords, k=5)
        rag_chain = self.prompt_manager.create_llm_chain(system=conf.rag_system_prompt, human=conf.rag_human_prompt, model=self.model, llm=self.llm)
        
        return rag_chain.invoke({"question": question, "context": context})

# This function sets up the tool in structured tool format, and it can be called in the main tool file to make the code flow neater
def rag_setup(conversation_data: ConversationData) -> Optional[any]:
    
    if not len(conversation_data.document_store):
        return None
    
    rag_tool = StructuredTool.from_function(
        func=anchor_to_rag_manager(conversation_data=conversation_data),
        name="RAG",
        description=f"""Only answers detailed user query asking for a specific value or term from 
        a text document stored in the system. The question has to include a specific detail that is included in the document, for example, what is the salary stated in the document A?
        Consider the SummaryQA tool first, and only choose this tool when a highly specific detail is needed from the document. Think again if the question is detailed enough to use this tool.
        Do not use it when the question does not include a specific detail it is looking for.
        Do not use it for csv documents.
        The list of text documents you have available are:\n 
        Text files: {", ".join([item.name for item in conversation_data.document_store])}""",
        args_schema=RAGInput
    )
    
    return rag_tool

# This function instantiates an object of the manager class and returns the tool function. This is used to define the structured tool in the function above.
def anchor_to_rag_manager(conversation_data):
    rag_manager = RAGManager(conversation_data=conversation_data)    
    return rag_manager.rag_tool