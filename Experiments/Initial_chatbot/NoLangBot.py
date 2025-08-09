import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from langchain.chains import ConversationChain

from langchain.memory import ConversationSummaryBufferMemory
import library.utils as utils
import library.configurations as conf


## Define this class so that objects of Document can be instantiated
class Document:
    # Initialise the document class that includes the text, embedding, and a description
    def __init__(self, text, conf):
        self.text = text
        self.embeddings = self.generate_embeddings(self, conf)
        self.summary = self.generate_summary(self, conf)
        
    # function that returns the embeddings
    def generate_embeddings(self, conf):
        embedding_model = conf.embedding_model
        doc_embeddings = embedding_model(self.text)

        return doc_embeddings
    
    def generate_summary(self, conf):
        llm = conf.llm
        summary = llm(conf.summary_message)
        return summary


class OpenAIChatBot:
    
    def __init__(self, conf):
        self.model = conf.model
        self.prompt_template = conf.template
        self.documents = []
    
    def choose_function(query, self):
        choice_prompt = """Given the user query and the list of function descriptions, return the number of the function that is most suitable for the task presented in the user query. 
        If none of the functions described are suitable or needed for the task, return 0. Only return a number, and do not generate any explanations or any other extra strings including punctuation marks.
        
        User Query:
        {{user_query}}

        Function descriptions
        1: Runs Wikipedia search and get page summaries.
        2: Stores the document included in the user query. The user query has to be a document to be stored.
        3. Retrieves the document from the database that is most relevant to the query given. The user query should ask for information regarding a document that was stored before.
        """
        
        function_llm = ConversationChain(llm = self.model)
        choice = function_llm(choice_prompt).strip()
        
        return choice
        
    def execute_function(self, query, utils):
        choice = self.choose_function(query)
        
        if choice == "1":
            context = utils.search_wikipedia(query)
        
        elif choice == '2':
            doc = utils.DocumentStoring(query)
            self.documents.append(doc)
            context = None
            
        elif choice == '3':
            doc = utils.DocumentRetrieval(query, self.documents)
            context = doc.text
        
        else:
            context = None
            
        prompt = self.prompt_template.format(user_query = query, context = context)
        
        return prompt
            
    
    def build_chain(self):
        agent_llm = ConversationChain(
            llm=self.model,
            memory=ConversationSummaryBufferMemory()
        )
        return agent_llm
                
    def run_agent(self, query):
        agent_llm = self.build_chain(self)
        prompt = self.execute_function(self, query, utils)
        
        message = agent_llm(prompt)
        
        return message