import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Set page title and layout
st.set_page_config(page_title="NextWordPredictor", layout="centered")

## Function to load model and tokenizer
def load_resources():
    try:
        # Load the trained LSTM model
        model = load_model("Artifacts/lstm_model.h5")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

    try:
        # Load the tokenizer
        with open("Artifacts/tokenizer.pickle", "rb") as file:
            tokenizer = pickle.load(file)
    except Exception as e:
        st.error(f"Error loading tokenizer: {e}")
        return None, None

    return model, tokenizer

# Load model and tokenizer
model, tokenizer = load_resources()

# Check if model and tokenizer are successfully loaded
if model is None or tokenizer is None:
    st.stop()

## Function to predict the next word
def predict_next_word(sample_text):
    try:
        max_sequence_len = model.input_shape[1] + 1  # Max sequence length
        token_list = tokenizer.texts_to_sequences([sample_text])[0]
        
        # If the tokenized input exceeds max length, trim it
        if len(token_list) >= max_sequence_len:
            token_list = token_list[-(max_sequence_len - 1)]
        
        # Pad sequences to ensure correct length
        token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding="pre")

        # Predict the next word using the LSTM model
        predicted = model.predict(token_list, verbose=0)
        predict_word_index = np.argmax(predicted, axis=1)

        # Find the word corresponding to the predicted index
        for word, index in tokenizer.word_index.items():
            if index == predict_word_index:
                return word 
        return None
    except Exception as e:
        st.error(f"Error during prediction: {e}")
        return None

# Streamlit App UI
st.title("Next Word Prediction with LSTM")

# Display input text box for user input
input_text = st.text_input("Enter the sequence of words:", placeholder="To be or not to be")

# Add some space for clarity
st.markdown("<br>", unsafe_allow_html=True)

# Predict button
if st.button("Predict Next Word"):
    if input_text.strip() == "":
        st.warning("Please enter some text to predict the next word.")
    else:
        # Show loading spinner while processing prediction
        with st.spinner("Predicting next word..."):
            next_word = predict_next_word(input_text)
        
        # Display result or error message
        if next_word:
            st.success(f"Next word: {next_word}")
        else:
            st.error("Sorry, couldn't predict the next word. Please check your input or model.")
