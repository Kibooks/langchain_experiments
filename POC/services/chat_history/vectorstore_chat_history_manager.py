#########################################################################################
# This is the old version of the chat history manager. Move to the next file
from langchain.llms.base import LLM
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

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
            k: int = 5,  # VectorStore expected results etc.
            embedding_model = None, # Embedding model we use for the vectorstore
            prompt_manager = None,
            model = None
    ):

        self.llm = llm
        self.k = k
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
        self.chain_decision = prompt_manager.create_decision_chain(system=self.decision_system, human=self.decision_human, llm=self.llm, model=model)
        
    def update_conversation(self, conversation: str, vectorstore):
        """updates the chat history with the current conversation"""
        docs = self._create_documents(conversation)
        
        # Store the document of the current conversation to the vectorstore
        vectorstore.add_documents(documents=docs)
        return vectorstore
    
    def get_history(self, vectorstore, user_input: str):
        # chosen_history = vectorstore.similarity_search(user_input, k=self.k, filter={"significance": "high"})
        chosen_history = vectorstore.similarity_search(user_input, k=self.k)
        # Initialising and generating the string for chat history. We join the chosen lines of chat history into one single string to pass into the context window in the prompt
        history = ""
        for doc in chosen_history:
            history = history + doc.page_content + "\n"
            
        return history

    def _create_documents(self, conversation):
        """creates a list of documents from the user question and AI response to store into the vectorstore"""
        decision = self.chain_decision.invoke({"input": conversation})
        
        splitted_text = self.text_splitter.create_documents([conversation])
        docs = [doc.page_content for doc in splitted_text]
        
        if decision == "yes":
            classification = "high"
        else:
            classification = "low"
            
        return [Document(page_content=doc, metadata={"significance": classification}) for doc in docs]
    


####################
# write a function that creates the new type of chat history container