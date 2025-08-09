#################################################################################################################################################
# This class is in charge of creating the prompts and the different types of chains to fit different tasks

from langchain_core.prompts import ChatPromptTemplate
from langchain.prompts import MessagesPlaceholder
from langchain_core.output_parsers.string import StrOutputParser
from langchain.agents.output_parsers import OpenAIFunctionsAgentOutputParser
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from langchain import hub

import configurations.configurations as conf
class PromptManager:
    
    def __init__(self, tokenizer = None) -> None:
        self.tokenizer = tokenizer
        
    def _create_prompt(self, system, human, model):
        """creates the prompt used in the llm chains"""
        
        # Here we allow the use of an open source LLM in the future
        if model == "open_source":
            chat = [
                {"role": "system", "content": system},
                {"role": "user", "content": human},
            ]
            tokenized_chat = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            prompt = ChatPromptTemplate(tokenized_chat)
            
            return prompt
        
        if model == "openai":
            prompt = ChatPromptTemplate([
                ("system", system),
                ("human", human),
            ])
            
            return prompt
        
    def _create_agent_prompt(self, system, human, model):
        """creates the prompt used in the llm chains"""
        if model == "open_source":
            chat = [
                {"role": "system", "content": system},
                {"role": "user", "content": human},
                {"role": "agent_scratchpad", "content": ""}
            ]
            tokenized_chat = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            prompt = ChatPromptTemplate(tokenized_chat)
            
            return prompt
        
        if model == "openai":
            prompt = ChatPromptTemplate([
                ("system", system),
                ("human", human),
                MessagesPlaceholder(variable_name="agent_scratchpad")
            ])
            
            return prompt   
    
    # This creates a normal LLM chain that is not for agents or rag
    def create_llm_chain(self, system, human, model, llm):
        """creates the llm chain"""
        chain = self._create_prompt(system, human, model) | llm | StrOutputParser()
        return chain
    
    # This creates an LLM chain that is used in an agentic system
    def create_agent_chain(self, system, human, model, llm):
        """creates the llm chain"""
        chain = self._create_agent_prompt(system, human, model) | llm | OpenAIFunctionsAgentOutputParser()
        return chain
    
    # This chain is used for RAG
    def create_rag_chain(self, llm = None, retriever = None, system = conf.rag_system_prompt, human = conf.rag_human_prompt, model = "openai"):
        """creates the RAG chain"""
        
        # prompt = hub.pull("rlm/rag-prompt")
        
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | self._create_prompt(system=system, human=human, model=model)
            | llm
            | StrOutputParser()
        )
        
        return rag_chain