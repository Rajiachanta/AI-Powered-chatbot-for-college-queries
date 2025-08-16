# College Query Chatbot

## 1. Brief Overview
This project is a chatbot developed for handling college-related FAQs.  
It helps students quickly find answers related to admissions, courses, fees, and general queries.

## 2. Tech Stack
- **Backend**: Python  
- **NLP**: Tokenization, lemmatization, keyword matching (NLTK, TF-IDF)  
- **Machine Learning**: Neural network using TensorFlow/Keras  
- **Dataset**: Excel/CSV file containing FAQs and their responses  
- **Interface**: Console-based interaction (with both typing and speech input)

## 3. Working Process
1. User enters (or speaks) a query.  
2. The chatbot processes the query using NLP techniques.  
3. The trained model + TF-IDF are used to predict intent.  
4. The most relevant answer is retrieved from the dataset.  
5. Response is displayed and spoken back using text-to-speech.

## 4. Project Structure
- `training.py` → Trains the chatbot model using the dataset (Book2.xlsx).  
- `chatbot.py` → Main chatbot logic (interaction, speech, prediction).  
- `Book2.xlsx` → Dataset with Tags, Patterns, and Responses.  
- `chatbot_model.h5` → Trained neural network model.  
- `words.pkl`, `classes.pkl`, `vectorizer.pkl`, `tag_vectors.pkl`, `preprocessed_data.pkl` → Saved resources for prediction.  
- `requirements.txt` → Dependencies needed to run the project.  
- `README.md` → Project documentation.

## 5. How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt

