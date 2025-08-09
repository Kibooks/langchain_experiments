#################################################################################################################################################
# This file contains the tool that search on wikipedia to answer the user question when needed

import wikipedia

from typing import Optional
import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file
openai.api_key = os.environ['OPENAI_API_KEY']

from langchain.tools import StructuredTool

# This class contains the function that defines the tool, and we put it into a class so that the conversation data can be included in the tool
class WikipediaSearchManager:
    def __init__(self):
        pass
    
    def search_wikipedia(self, query: str) -> str:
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
    

# This function sets up the tool in structured tool format, and it can be called in the main tool file to make the code flow neater
def wikipedia_search_setup() -> Optional[any]:
    
    wikipedia_tool = StructuredTool.from_function(
        func=anchor_to_wikipedia_search_manager(),
        name="SearchWikipedia",
        description="""Run Wikipedia search and get page summaries."""
    )
    
    return wikipedia_tool

# This function instantiates an object of the manager class and returns the tool function. This is used to define the structured tool in the function above.
def anchor_to_wikipedia_search_manager():
    wikipedia_search_manager = WikipediaSearchManager()    
    return wikipedia_search_manager.search_wikipedia