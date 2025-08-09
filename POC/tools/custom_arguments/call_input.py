#################################################################################################################################################
# This file contains the class for the custom input for the call document and call csv tools. Following this file will be the other custom input class
# for different tools in the agentic workflow

from pydantic.v1 import BaseModel, Field

class CallInput(BaseModel):
    name: str = Field(description="the name or description of the document mentioned in the user input to retrieve from the store")