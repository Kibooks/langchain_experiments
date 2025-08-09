#################################################################################################################################################
# This dataclass is for the csv documents stored. The name embedding is added to make it easier to search for documents by name.
# Also, we assign a csv agent that can be used to analyse the content inside the specific csv document.
from dataclasses import dataclass
from typing import Any

@dataclass
class CSVData:
    name: str
    name_embedding: Any
    content: Any
    csv_agent: Any