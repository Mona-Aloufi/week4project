import streamlit as st
import requests

# Set page title
st.markdown("# Iris Flower Classification")


st.markdown("**Enter the features of the Iris flower:**")

# Take user input using sliders
sepal_length = st.slider("*Sepal Length (cm)*", 0.0, 10.0, 5.0)
sepal_width = st.slider("Sepal Width (cm)", 0.0, 5.0, 3.0)
petal_length = st.slider("Petal Length (cm)", 0.0, 10.0, 4.0)
petal_width = st.slider("Petal Width (cm)", 0.0, 5.0, 2.0)

# Button to make prediction
if st.button("Predict"):
    # Prepare the data as JSON
    data = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width
    }
    
    # Send POST request to FastAPI
    try:
        response = requests.post("http://127.0.0.1:8000/predict", json=data)
        response.raise_for_status()  # Raise error if request failed
        result = response.json()
        st.success(f"Predicted Iris class: {result['prediction']}")
    except requests.exceptions.RequestException as e:
        st.error(f"Error: {e}")
