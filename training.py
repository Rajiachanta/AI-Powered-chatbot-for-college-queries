import pandas as pd
import numpy as np
import nltk
import pickle
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD

# Download NLTK resources
nltk.download('punkt')
nltk.download('wordnet')

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

def load_and_preprocess_data(file_path):
    """Load and preprocess the Excel data"""
    df = pd.read_excel(file_path)
    
    # Expand comma-separated patterns into separate rows
    expanded_rows = []
    for _, row in df.iterrows():
        patterns = [p.strip() for p in str(row['Patterns']).split(',') if p.strip()]
        responses = str(row['Responses']).strip()
        
        for pattern in patterns:
            expanded_rows.append({
                'Tag': row['Tag'].strip(),
                'Patterns': pattern,
                'Responses': responses
            })
    
    return pd.DataFrame(expanded_rows)

def prepare_training_data(df):
    """Prepare data for neural network training"""
    words = []
    classes = []
    documents = []
    ignore_letters = ['?', '!', '.', ',']

    for _, row in df.iterrows():
        pattern = row['Patterns']
        tag = row['Tag']
        
        # Tokenize and lemmatize
        word_list = nltk.word_tokenize(pattern)
        word_list = [lemmatizer.lemmatize(word.lower()) for word in word_list if word not in ignore_letters]
        
        words.extend(word_list)
        documents.append((word_list, tag))
        
        if tag not in classes:
            classes.append(tag)
    
    # Remove duplicates and sort
    words = sorted(set(words))
    classes = sorted(set(classes))
    
    return words, classes, documents

def create_model(input_shape, output_shape):
    """Create the neural network model"""
    model = Sequential()
    model.add(Dense(128, input_shape=(input_shape,), activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.5))
    model.add(Dense(output_shape, activation='softmax'))
    
    sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
    model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
    
    return model

def main():
    # Load and preprocess data
    df = load_and_preprocess_data('Book2.xlsx')
    df.to_pickle('preprocessed_data.pkl')  # Save cleaned data
    
    # Prepare training data
    words, classes, documents = prepare_training_data(df)
    
    # Save words and classes
    pickle.dump(words, open('words.pkl', 'wb'))
    pickle.dump(classes, open('classes.pkl', 'wb'))
    
    # Create training data
    training = []
    output_empty = [0] * len(classes)
    
    for doc in documents:
        bag = []
        word_patterns = doc[0]
        word_patterns = [lemmatizer.lemmatize(word.lower()) for word in word_patterns]
        
        for word in words:
            bag.append(1) if word in word_patterns else bag.append(0)
        
        output_row = list(output_empty)
        output_row[classes.index(doc[1])] = 1
        training.append([bag, output_row])
    
    # Shuffle and split
    np.random.shuffle(training)
    train_x = np.array([item[0] for item in training])
    train_y = np.array([item[1] for item in training])
    
    # Create and train model
    model = create_model(len(train_x[0]), len(train_y[0]))
    model.fit(train_x, train_y, epochs=200, batch_size=5, verbose=1)
    model.save('chatbot_model.h5')
    
    # Create TF-IDF vectorizer for fallback
    tag_patterns = df.groupby('Tag')['Patterns'].apply(lambda x: ' '.join(x)).to_dict()
    vectorizer = TfidfVectorizer(stop_words='english')
    tag_vectors = {tag: vectorizer.fit_transform([patterns]) for tag, patterns in tag_patterns.items()}
    
    pickle.dump(vectorizer, open('vectorizer.pkl', 'wb'))
    pickle.dump(tag_vectors, open('tag_vectors.pkl', 'wb'))
    
    print("Training completed successfully!")

if __name__ == "__main__":
    main()