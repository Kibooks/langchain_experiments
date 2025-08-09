#################################################################################################################################################
# This dataclass is for the text documents stored. We create a vectorstore for each document that contains the splitted content of the document to enable 
# more efficient RAG process when we call the tools

from dataclasses import dataclass
from typing import Any

@dataclass
class DocumentData:
    name: str
    name_embedding: Any
    content: Any
    vectorstore: Any