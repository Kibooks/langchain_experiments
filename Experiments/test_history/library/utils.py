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
from langchain.memory import ConversationBufferMemory
from langchain.agents import AgentExecutor
from sklearn.metrics.pairwise import cosine_similarity
import library.configurations as conf
import wikipedia

## Define this class so that objects of Document can be instantiated
class Document:
    # Initialise the document class that includes the text, embedding, and a description
    def __init__(self, text):
        self.text = text
        self.embeddings = None
        self.summary = None
        
    # function that returns the embeddings
    def generate_embeddings(self, conf):
        embedding_model = conf.embedding_model
        doc_embeddings = embedding_model(self.text)

        return doc_embeddings
    
    def generate_summary(self, conf):
        llm = conf.llm
        summary = llm(conf.summary_message)
        return summary
    

### Define the tools here
# this tool searches the keyword in the user query on wikipedia to generate an answer

@tool
def search_wikipedia(query: str) -> str:
    """Run Wikipedia search and get page summaries."""
    page_titles = wikipedia.search(query)
    summaries = []
    for page_title in page_titles[: 3]:
        try:
            wiki_page =  wikipedia.page(title=page_title, auto_suggest=False)
            summaries.append(f"Page: {page_title}\nSummary: {wiki_page.summary}")
        except (
            wikipedia.wiki_client.exceptions.PageError,
            wikipedia.wiki_client.exceptions.DisambiguationError,
        ):
            pass
    if not summaries:
        return "No good Wikipedia Search Result was found"
    return "\n\n".join(summaries)


# A tool used to store the document when the user provides one in the input
@tool
def DocumentStoring(query, conf) -> Document:
    """Store the document included in the user query"""
    doc = Document(query)
    doc.generate_embeddings(conf)
    doc.generate_summary(conf)
    return doc


# A tool used to retrieve the document from a database that is most relevant to the input query according to text embeddings
@tool
def DocumentRetrieval(query, database, conf, top_k, threshold) -> Document:
    """Retrieve the document from the database that is most relevant to the query given"""
    similarities = [cosine_similarity(query, document.embedding) for document in database]
    chosen_index = similarities.index(max(similarities))
    return database[chosen_index]
    
    
    
tools = [search_wikipedia, DocumentStoring, DocumentRetrieval]

###############################################


###############################
# This just declares the functions that are not in tools format so we can just use them without langchain

def search_wikipedia(query: str) -> str:
    """Run Wikipedia search and get page summaries."""
    page_titles = wikipedia.search(query)
    summaries = []
    for page_title in page_titles[: 3]:
        try:
            wiki_page =  wikipedia.page(title=page_title, auto_suggest=False)
            summaries.append(f"Page: {page_title}\nSummary: {wiki_page.summary}")
        except (
            wikipedia.wiki_client.exceptions.PageError,
            wikipedia.wiki_client.exceptions.DisambiguationError,
        ):
            pass
    if not summaries:
        return "No good Wikipedia Search Result was found"
    return "\n\n".join(summaries)

# A tool used to store the document when the user provides one in the input
def DocumentStoring(query, conf) -> Document:
    """Store the document included in the user query"""
    doc = Document(query)
    doc.generate_embeddings(conf)
    doc.generate_summary(conf)
    return doc

# A tool used to retrieve the document from a database that is most relevant to the input query according to text embeddings
def DocumentRetrieval(query, database) -> Document:
    """Retrieve the document from the database that is most relevant to the query given"""
    similarities = [cosine_similarity(query, document.embedding) for document in database]
    chosen_index = similarities.index(max(similarities))
    return database[chosen_index]

################################
# For loading Llama3.1 model
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    
def create_sft_bnb_config(bits = 4):
    bnb_config = None
    if bits == 4:
        print(f"4Bit quantification applied!")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    elif bits == 8:
        print(f"8Bit quantification applied!")
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True
        )        
    else:
        print(f"No quantification applied!")
        bnb_config = None

    return bnb_config

def load_llm_model(model_name, bnb_config, add_eos_token=True, max_memory = f'{40960}MB'):
    
    n_gpus = torch.cuda.device_count()
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto", # dispatch efficiently the model on the available resources
        max_memory = {i: max_memory for i in range(n_gpus)},
        #torch_dtype=torch.bfloat16,
    )   
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, add_eos_token=add_eos_token)


    return model, tokenizer