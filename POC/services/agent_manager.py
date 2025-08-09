#################################################################################################################################################
# This file contains the agent manager class that manages the main structure of the agentic process

from langchain.agents.format_scratchpad import format_to_openai_functions
from langchain.schema.runnable import RunnablePassthrough
from langchain.agents import AgentExecutor
from langchain.tools.render import format_tool_to_openai_function

import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from tools.tools import tools

class AgentManager:
    
    def __init__(self, embedding_model = None, prompt_manager = None, system_prompt = None, llm = None, human_prompt = None, model = None) -> None:
        self.tool_list = []
        self.functions = []
        self.llm = llm
        self.system_prompt = system_prompt
        self.human_prompt = human_prompt
        self.model = model
        self.embedding_model = embedding_model
        self.prompt_manager = prompt_manager
        self.chain = self.prompt_manager.create_agent_chain(system=system_prompt, human=human_prompt, llm=self.llm, model=model)
        self.agent_executor = None
        
    def _create_agent(self):
        """creates the agent executor"""
        agent_chain = RunnablePassthrough.assign(agent_scratchpad= lambda x: format_to_openai_functions(x["intermediate_steps"])) | self.chain
        agent_executer = AgentExecutor(agent=agent_chain, tools=self.tool_list, verbose=True)
        return agent_executer

    # This functions updates the agent every time a document is uploaded since the tools work differently with different documents in the store
    def agent_setup(self, conversation_data):
        
        # initialise the tools and binds the tools to the llm so that the llm can acknowledge and use the tools
        self.tool_list = tools(conversation_data=conversation_data).tool_list
        self.functions = [format_tool_to_openai_function(f) for f in self.tool_list]
        self.llm = self.llm.bind(functions=self.functions)

        self.chain = self.prompt_manager.create_agent_chain(system=self.system_prompt, human=self.human_prompt, llm=self.llm, model=self.model)
        
        self.agent_executor = self._create_agent()