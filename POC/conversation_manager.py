#################################################################################################################################################
# In this script, we define the class for a conversation analyser. It encompasses the functionality of a conversation agent that can store and retrieve chat history, 
# and use tools when appropriate to deliver high quality answer to the users' questions.
# At the end of the script, we included a main function that instantiates the class with llama3.1 llm and OpenAIEmbeddings model

from langchain.llms.base import LLM
from langchain_openai import ChatOpenAI
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

import configurations.configurations as conf 
from utils.utils import load_llm_model, create_sft_bnb_config
from services.chat_history.workbook_chat_history_manager import ChatHistoryManager
from services.prompt_manager import PromptManager
from services.data_models.conversation_data import ConversationData
from data_model.user_message import UserMessage
from services.agent_manager import AgentManager
from services.csv_manager.csv_manager import CsvManager
from services.document_manager.document_manager import DocumentManager
class ConversationExecutor:

    def __init__(
            self,
            llm: LLM = None,  # LLM  to use
            system_prompt: str = None,  # Prompt for the system
            human_prompt: str = None,  # Template of the human interaction prompt (history and input tags)
            chunk_size: int = 1600,
            chunk_overlap: int = 100,
            k_from_old_history: int = 5,  # VectorStore expected results etc.
            k_from_direct_history: int = 5,
            tokenizer = None, # The tokenizer of the llm used for the process
            embedding_model = None, # Embedding model we use for the vectorstore
            model = None
    ):
        self.llm = llm
        # self.k = k
        self.embedding_model = embedding_model
        # self.chunk_size=chunk_size
        # self.chunk_overlap=chunk_overlap
        self.conversation_cache = {}
        self.prompt_manager = PromptManager(tokenizer=tokenizer)
        self.system_prompt = system_prompt
        self.human_prompt = human_prompt
        self.history_manager = ChatHistoryManager(
            llm=llm,  # LLM  to use
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            k_from_old_history=k_from_old_history,  # VectorStore expected results etc.
            k_from_direct_history=k_from_direct_history,
            prompt_manager=self.prompt_manager,
            model=model,
            embedding_model=embedding_model
        )
        self.model = model
        self.agent_manager = AgentManager(
            embedding_model=self.embedding_model,
            prompt_manager=self.prompt_manager,
            system_prompt=self.system_prompt,
            human_prompt=self.human_prompt,
            llm=self.llm,
            model=self.model)
        self.csv_manager = CsvManager()
        self.document_manager = DocumentManager()

    # ############################################################################################# CONVERSATION MANAGER

    def _get_conversation_manager(self, conversation_id: str) -> ConversationData:
        """Recovery manager for the required conversation"""
        if conversation_id not in self.conversation_cache:
            raise Exception(f"Not valid manager for the given conversation {conversation_id}")
        return self.conversation_cache[conversation_id]

    def _set_conversation_manager(self, conversation_id: str, conversation_manager: ConversationData):
        """Store manager for the conversation"""
        self.conversation_cache[conversation_id] = conversation_manager

    def _drop_conversation_manager(self, conversation_id: str):
        if conversation_id in self.conversation_cache:
            del self.conversation_cache[conversation_id]

    # ############################################################################################### CONVERSATION LOGIC

    def init_conversation(self, conversation_id: str):
        """Initialize a new conversation"""
        # Generate the conversation manager for the conversation
        conversation_manager = ConversationData(
            chat_history = self.history_manager.initialise_chat_history(),
            document_store = self.document_manager.initialise_document_store(),
            csv_store = self.csv_manager.initialise_csv_store()
        )
        
        # Store the conversation manager
        self._set_conversation_manager(conversation_id=conversation_id, conversation_manager=conversation_manager)

    def close_conversation(self, conversation_id: str):
        """Close a conversation"""
        self._drop_conversation_manager(conversation_id=conversation_id)

    def upload_document(self, conversation_id: str, content: str, metadata: dict):
        """upload a document, can be either a text file or a csv"""
        conversation_manager = self._get_conversation_manager(conversation_id)
        
        # We store the content according to the metadata that comes along with the content
        if metadata["type"] == "text":
            conversation_manager.document_store = self.document_manager.update_document_store(
                document_store=conversation_manager.document_store, 
                metadata=metadata,
                content=content)
        
        if metadata["type"] == "csv":
            conversation_manager.csv_store = self.csv_manager.update_csv_store(
                csv_store=conversation_manager.csv_store, 
                metadata=metadata,
                content=content, 
                llm=self.llm)
            
        self._set_conversation_manager(conversation_id=conversation_id, conversation_manager=conversation_manager)
        return
    
    def human_interaction(self, conversation_id: str, user_input: UserMessage) -> str:
        """Human interaction in the given conversation"""
        # Choosing the relevant history conversation from the vectorstore
        conversation_manager = self._get_conversation_manager(conversation_id)
        
        # create the tools in the agent with the new conversation data
        self.agent_manager.agent_setup(conversation_data=conversation_manager)
        
        chosen_history = self.history_manager.get_history(history_store=conversation_manager.chat_history, user_input=user_input)
        
        # Invoke the main q and a chain to get the response
        response = self.agent_manager.agent_executor.invoke(
        {
            "history": chosen_history,
            "input": user_input.message
        })
        # response_content = response.content
        # for llama3.1 outputs we have to trim the output so that we do not include the start and end of sentence tokens
        # response_content = response.split("<|start_header_id|>assistant<|end_header_id|>")[-1].strip()
        # response_content = response
        
        response_content = response["output"]
        
        print("Human:\n" + user_input.message)
        # print("History chosen:\n" + history)
        print("AI response:\n" + response_content)
        # print(str(response.response_metadata["token_usage"]) + "\n")

        conversation_manager.chat_history = self.history_manager.update_history(user_input=user_input, ai_response=response_content, history_store=conversation_manager.chat_history)
        
        # Store the updates conversation manager
        self._set_conversation_manager(conversation_id=conversation_id, conversation_manager=conversation_manager)

        return response

    def remove_human_interaction(self, conversation_id: str, user_input: UserMessage) -> str:
        conversation_manager = self._get_conversation_manager(conversation_id)
        
        conversation_manager.chat_history = self.history_manager.remove_message(user_input=user_input, history_store=conversation_manager.chat_history)
        
        # Store the updates conversation manager
        self._set_conversation_manager(conversation_id=conversation_id, conversation_manager=conversation_manager)
        
        return True
    # ############################################################################################### YOUR LOGIC

    # You can create here your own functions
    # or you can create your classes/scripts in other files to import if you think they have enough relevance for
    # them shelves
    
######################################################################################################################
# Below we define a main function that initialises a conversation agent using the class above. This main function declares a conversation analyser with 
# Llama3.1 model as the llm
    
def main():
    # # Common LLM for all the
    # model_path = conf.llama3_path
    # bits = 4
    # bnb_config = create_sft_bnb_config(bits=bits)
    # # bnb_config = None
    # model, tokenizer = load_llm_model(model_path, bnb_config, add_eos_token=True)

    # # Initialize the Llama3.1 pipeline and the llm we are going to use in the conversation chain
    # pipe = pipeline(
    #     task="text-generation",
    #     model=model,
    #     tokenizer=tokenizer,
    #     max_new_tokens=512
    #     )

    # llm=HuggingFacePipeline(pipeline=pipe)

    # # Prompts
    # system_prompt = conf.system_prompt_template
    # human_prompt_template = conf.human_prompt_template

    # conversation_executor = ConversationExecutor(
    #     llm=llm,  
    #     system_prompt=system_prompt, 
    #     human_prompt_template=human_prompt_template, 
    #     chunk_size=conf.chunk_size,
    #     chunk_overlap=conf.chunk_overlap,
    #     k=conf.top_k,  
    #     tokenizer = tokenizer,
    #     # The `decision` parameter in the `ConversationExecutor` class seems to be missing from the
    # provided code snippet. It is referenced in the commented out section of the `main`
    # function where the `ConversationExecutor` is instantiated.
    # decision_human=conf.decision_human,
    #     decision_system=conf.decision_system,
    #     embedding_model = conf.embedding_model, 
    # )
    
    ###############################################
    # Below is for instantiating an openai conversation executer
    llm = ChatOpenAI(temperature=0)
    
    conversation_executor = ConversationExecutor(
        llm=llm,  
        system_prompt=conf.system_prompt, 
        human_prompt=conf.human_prompt, 
        chunk_size=conf.chunk_size,
        chunk_overlap=conf.chunk_overlap,
        k_from_old_history=5,  # VectorStore expected results etc.
        k_from_direct_history=5,  
        tokenizer=None,
        embedding_model=conf.embedding_model, 
        model="openai"
    )

    return conversation_executor

if __name__ == '__main__':
    main()
