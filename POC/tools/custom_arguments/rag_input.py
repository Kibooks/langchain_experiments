from pydantic.v1 import BaseModel, Field

class RAGInput(BaseModel):
    name: str = Field(description="the name or description of the document mentioned in the user input to retrieve from the store")
    question: str = Field(description="the question asked by the user in the user input")
    keywords: str = Field(description="the keywords in the question")