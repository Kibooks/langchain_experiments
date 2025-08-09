import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from langchain.agents import tool

from langchain.chat_models import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.tools.render import format_tool_to_openai_function
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain.prompts import MessagesPlaceholder
from langchain.agents.format_scratchpad import format_to_openai_functions
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.agent import AgentFinish
from langchain.text_splitter import RecursiveCharacterTextSplitter

import library.documents as doc

from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import DocArrayInMemorySearch
from langchain.schema.runnable import RunnableMap
from langchain.schema.output_parser import StrOutputParser
from langchain.memory import ConversationSummaryBufferMemory
from langchain.agents import AgentExecutor

import library.utils as utils
import library.configurations as conf

from pydantic import BaseModel
from abc import ABC, abstractmethod

# We use classes to: 1) Reduce repeated code, 2) Allow dynamicism and 3) Package things neatly.
class ChatBot(ABC, BaseModel):
    
    model_name: str 
    
    @abstractmethod
    def build_chain(self, **kwargs):
        return NotImplementedError()
    
    @abstractmethod
    def run_agent(self, **kwargs):
        raise NotImplementedError()



class OpenAIChatBot(ChatBot):
    
    model_name = 'gpt-4o-mini'
    
    def __init__(self, utils):
        self.model = utils.model
        self.prompt = utils.prompt
        self.functions = ChatBot._build_functions(tools=utils.tools)
        self.document = None

    @classmethod
    def _build_functions(cls, utils):
        return [format_tool_to_openai_function(f) for f in utils.tools]
    
    # This version is for RAG. Actually we changed the prompt so that the model doesn't care about any other document if none is provided. It only uses rag when extra document is provided
    # def build_chain(self):   
    #     return RunnablePassthrough.assign(
    #         agent_scratchpad = lambda x: format_to_openai_functions(x["intermediate_steps"])
    #     ) | RunnableMap({
    #         "context": lambda x: utils.retriever.get_relevant_documents(x["question"]),
    #         "question": lambda x: x["question"]
    #     }) | self.prompt | self.model | OpenAIFunctionsAgentOutputParser()
    
    # In this version we do not use RAG in the chain
    # def build_chain(self):
    #     return RunnablePassthrough.assign(
    #         agent_scratchpad = lambda x: format_to_openai_functions(x["intermediate_steps"])
    #     ) | self.prompt | self.model | OpenAIFunctionsAgentOutputParser()

    def build_chain(self):   
        chain = RunnablePassthrough.assign(
            agent_scratchpad = lambda x: format_to_openai_functions(x["intermediate_steps"])
        ) | RunnableMap({
            "context": lambda x: utils.retriever.get_relevant_documents(x["question"]),
            "user_query": lambda x: x["user_query"]
        }) | self.prompt | self.model | OpenAIFunctionsAgentOutputParser()
    
    def create_agent(self, utils):
        memory = ConversationSummaryBufferMemory(return_messages=True,memory_key="chat_history")   
        chain = self.build_chain(self)
        qa = AgentExecutor(agent=chain, tools=utils.tools, verbose=False, memory=memory)
        return qa
        
    def run_agent(self, query):
        return self.create_agent().invoke(query)