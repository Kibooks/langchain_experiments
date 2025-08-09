#################################################################################################################################################
# This is the chat history manager for the current workbook format that we are using. This class manages the process of initialising, getting, updating, and removing chat history
from langchain.llms.base import LLM
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma

from data_model.user_message import UserMessage
from services.data_models.chat_history import ChatHistory

class ChatHistoryManager:
    
    decision_system = """You are an intelligent agent that is excellent at analysing text. The human will input a text that is part of a conversation, and you have to decide whether the text contains useful information 
    that should be stored or it is not significant enough to be helpful. For example, a question with no answer or detailed information is not useful, and an answer that simply acknowledge an action or agrees with
    a statement is not useful."""

    decision_human = """Output yes if you think the input text is useful and no otherwise. Only output yes or no, do not generate any explanation or extra characters.\n{input}"""
    
    def __init__(
            self,
            llm: LLM = None,  # LLM  to use
            chunk_size: int = 1600,
            chunk_overlap: int = 100,
            k_from_old_history: int = 5,  # VectorStore expected results etc.
            k_from_direct_history: int = 5,
            embedding_model = None, # Embedding model we use for the vectorstore
            prompt_manager = None,
            model = None
    ):

        self.llm = llm
        self.k_from_old_history = k_from_old_history
        self.k_from_direct_history = k_from_direct_history
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            keep_separator=False,
            length_function=len,
            # length_function=lambda x: len(x.split(" ")), # If you want to count by words the size
            # separators=["\n\n", "\n", " ", ""],
            add_start_index=True
        )
        self.embedding_model = embedding_model
        self.chain_decision = prompt_manager.create_llm_chain(system=self.decision_system, human=self.decision_human, llm=self.llm, model=model)
        
    def update_history(self, user_input: UserMessage, ai_response:str, history_store):
        """updates the chat history with the current conversation"""
        # We delete the element that has the same identifier as the user input
        history_store = self.remove_message(history_store=history_store, user_input=user_input)
            
        # We initialise a conversation chat history object to store the user input and the ai message together
        conversation = ChatHistory(
            identifier=user_input.identifier,
            user_message=user_input.message,
            ai_response=ai_response
        )
        
        history_store.append(conversation)
        return history_store
    
    def remove_message(self, history_store, user_input: UserMessage):
        # We delete the element that has the same identifier as the user input
        for i in range(len(history_store)):
            if history_store[i].identifier == user_input.identifier:
                history_store.pop(i)
                break
        
        return history_store

    def get_history(self, history_store, user_input: UserMessage):
        # chosen_history = vectorstore.similarity_search(user_input, k=self.k, filter={"significance": "high"})
        # direct_history = history_store["direct_history"] # This is the latest history we are going to directly use
        # vectorstore = history_store["vector_store"] 
        
        history_store = self.remove_message(history_store=history_store, user_input=user_input)
        
        direct_history = history_store[-self.k_from_direct_history:]
        old_history = history_store[:-self.k_from_direct_history]
        vectorstore = self.create_vectorstore()
        
        old_history_combined = [conv.user_message + "\n" + conv.ai_response for conv in old_history]
        
        for conversation in old_history_combined:
            vectorstore.add_documents(documents=self._create_documents(conversation))
            
        # We choose the rest of the history using vectorstore embedding similarity search
        chosen_history = vectorstore.similarity_search(user_input.message, k=self.k_from_old_history)
        
        # We join the chosen lines of chat history into one single string to pass into the context window in the prompt
        history_string = "\n".join([conv.user_message + "\n" + conv.ai_response for conv in direct_history]) + "\n"
        
        for doc in chosen_history:
            history_string = history_string + doc.page_content + "\n"
            
        return history_string

    def _create_documents(self, conversation):
        """creates a list of documents from the user question and AI response to store into the vectorstore"""
        decision = self.chain_decision.invoke({"input": conversation})

        splitted_text = self.text_splitter.create_documents([conversation])
        docs = [doc.page_content for doc in splitted_text]
        
        # we give the chat history a metadata, significance, to decide whether it shall be chosen as context
        if decision == "yes":
            classification = "high"
        else:
            classification = "low"
            
        return [Document(page_content=doc, metadata={"significance": classification}) for doc in docs]
    
    def initialise_chat_history(self):
        """initialises the chat history storage in the conversation data"""
        return []
    
    def create_vectorstore(self):
        # Initialise the Chroma vectorstore for chat history embedding retrieval
        vector_store = Chroma( 
            collection_name="vector_store",
            embedding_function=self.embedding_model
        )
        return vector_store