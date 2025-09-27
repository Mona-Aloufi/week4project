# Data Handling
import pickle
import numpy as np
from pydantic import BaseModel

# Server
from fastapi import FastAPI

app = FastAPI()

# Initialize files
MODEL_PATH = "/mnt/c/Users/monaa/Downloads/fastAPI_demo (1)/fastAPI_demo/models/iris_model.pickle"
FEATURES_PATH = "/mnt/c/Users/monaa/Downloads/fastAPI_demo (1)/fastAPI_demo/models/iris_features.pickle"

clf = pickle.load(open(MODEL_PATH, 'rb'))
features = pickle.load(open(FEATURES_PATH, 'rb'))

class IrisData(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

@app.get('/')
def index():
    return {"message": "Welcome to Iris Classification Application..."}

CLASS_NAMES = ["setosa", "versicolor", "virginica"]

@app.post("/predict")
def predict(data: IrisData):
    data_dict = data.dict()
    to_predict = np.array([data_dict[feature] for feature in features]).reshape(1, -1)
    prediction = clf.predict(to_predict).tolist()
    return {"prediction": CLASS_NAMES[prediction[0]]}
