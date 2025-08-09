from pydantic.v1 import BaseModel, Field

class SummaryInput(BaseModel):
    name: str = Field(description="the name or description of the document mentioned in the user input to retrieve from the store")
    type: int = Field(description="the type of the document mentioned in the user input. Return 1 if it is a csv document, and return 2 if it is a text document.")