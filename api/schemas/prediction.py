from pydantic import BaseModel, Field


class CustomerPredictionRequest(BaseModel):
    CreditScore: int = Field(ge=0)
    Age: int = Field(ge=0)
    Tenure: int = Field(ge=0)

    Balance: float = Field(ge=0)
    NumOfProducts: int = Field(ge=1)
    EstimatedSalary: float = Field(ge=0)

    Satisfaction_Score: int = Field(ge=0)
    Point_Earned: int = Field(ge=0)

    Geography: str
    Gender: str
    Card_Type: str

    HasCrCard: int = Field(ge=0, le=1)
    IsActiveMember: int = Field(ge=0, le=1)


class BatchPredictionRequest(BaseModel):
    customers: list[CustomerPredictionRequest] = Field(min_length=1, max_length=100)
