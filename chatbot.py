import random
import pickle
import numpy as np
import pandas as pd
import nltk
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import speech_recognition as sr
import pyttsx3

# Initialize components
lemmatizer = WordNetLemmatizer()

class CollegeChatbot:
    def __init__(self):
        self.load_resources()
        self.recognizer = sr.Recognizer()
        self.engine = pyttsx3.init()
        voices = self.engine.getProperty('voices')
        self.engine.setProperty('voice', voices[1].id) 
        
    def load_resources(self):
        """Load all necessary resources"""
        try:
            self.words = pickle.load(open('words.pkl', 'rb'))
            self.classes = pickle.load(open('classes.pkl', 'rb'))
            self.model = load_model('chatbot_model.h5')
            self.df = pd.read_pickle('preprocessed_data.pkl')
            self.vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
            self.tag_vectors = pickle.load(open('tag_vectors.pkl', 'rb'))
            print("All resources loaded successfully!")
        except Exception as e:
            print(f"Error loading resources: {e}")
            exit()

    def listen_to_user(self):
        """Listen to user speech input"""
        with sr.Microphone() as source:
            print("Listening...")
            audio = self.recognizer.listen(source)
            
            try:
                print("Recognizing...")
                text = self.recognizer.recognize_google(audio)
                print(f"You: {text}")
                return text
            except sr.UnknownValueError:
                return None
            except sr.RequestError:
                return None

    def speak(self, text):
        """Convert text to speech"""
        self.engine.say(text)
        self.engine.runAndWait()

    def clean_up_sentence(self, sentence):
        """Tokenize and lemmatize sentence"""
        sentence_words = nltk.word_tokenize(sentence)
        return [lemmatizer.lemmatize(word.lower()) for word in sentence_words]

    def bow(self, sentence):
        """Create bag of words vector"""
        sentence_words = self.clean_up_sentence(sentence)
        bag = [0] * len(self.words)
        for s in sentence_words:
            for i, w in enumerate(self.words):
                if w == s:
                    bag[i] = 1
        return np.array(bag)

    def predict_intent_tfidf(self, sentence):
        """Fallback intent prediction using TF-IDF"""
        vec = self.vectorizer.transform([sentence])
        similarities = {
            tag: cosine_similarity(vec, tag_vec)[0][0]
            for tag, tag_vec in self.tag_vectors.items()
        }
        best_tag = max(similarities.items(), key=lambda x: x[1])
        return [{'intent': best_tag[0], 'probability': str(best_tag[1])}]

    def predict_intent(self, sentence):
        """Predict intent using both models"""
        # First try neural network
        bow_result = self.bow(sentence)
        res = self.model.predict(np.array([bow_result]), verbose=0)[0]
        results = [[i, r] for i, r in enumerate(res) if r > 0.25]
        
        if not results:  # Fallback to TF-IDF
            return self.predict_intent_tfidf(sentence)
        
        results.sort(key=lambda x: x[1], reverse=True)
        return [{'intent': self.classes[r[0]], 'probability': str(r[1])} for r in results]

    def get_best_response(self, intent, user_query):
        """Find the best matching response for the intent"""
        responses = self.df[self.df['Tag'] == intent]
        
        if responses.empty:
            return "I don't have information about that."
            
        # Find the most similar pattern
        patterns = responses['Patterns'].tolist()
        best_match_idx = np.argmax([
            nltk.edit_distance(user_query.lower(), pattern.lower())
            for pattern in patterns
        ])
        
        return responses.iloc[best_match_idx]['Responses']

    def process_query(self, message):
        """Process user query and return response"""
        if not message or message.strip() == "":
            return "I didn't receive your question. Could you please repeat?"
            
        # Predict intent
        intents = self.predict_intent(message)
        
        if not intents:
            return "I'm not sure how to answer that. Could you rephrase?"
            
        # Get best response
        response = self.get_best_response(intents[0]['intent'], message)
        return response

    def run(self):
        """Main chatbot interaction loop"""
        print("College Query Chatbot initialized. Type 'exit' to quit.")
        
        while True:
            print("\nChoose input method:")
            print("1. Type your question")
            print("2. Speak your question")
            print("3. Exit")
            
            choice = input("Enter your choice (1-3): ")
            
            if choice == '1':
                message = input("You: ")
            elif choice == '2':
                print("Speak now...")
                message = self.listen_to_user()
                if message is None:
                    print("Sorry, I didn't catch that. Please try again.")
                    continue
            elif choice == '3':
                print("Goodbye!")
                break
            else:
                print("Invalid choice. Please try again.")
                continue
                
            if message.lower() == 'exit':
                print("Goodbye!")
                break
                
            response = self.process_query(message)
            print("Bot:", response)
            self.speak(response)

if __name__ == "__main__":
    bot = CollegeChatbot()
    bot.run()