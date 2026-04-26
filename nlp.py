import nltk
import spacy
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from collections import Counter

nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
nltk.download('averaged_perceptron_tagger_eng')


nlp = spacy.load("en_core_web_sm")

text = "Sohail is studing nlp. He is typing code in VS code."

tokens = word_tokenize(text)
print("\nTokens:")
print(tokens)

stop_word = set(stopwords.words('english'))
filtered_tokens=[word for word in tokens if word.isalnum and word.lower() not in stop_word]
print(tokens)

stemmer = PorterStemmer()


stemmed_word= [stemmer.stem(word) for word in filtered_tokens]

print(f"\n Stemming: {stemmed_word}")

lemmatizer = WordNetLemmatizer()
lemmatized_words=[lemmatizer.lemmatize(word) for word in filtered_tokens]

print(f"\nLemmatization: {lemmatized_words}")

pos_tags=nltk.pos_tag(tokens)

print(f"\nPOS Tagging: {pos_tags}")

doc = nlp(text)
print("\nNamed Entites:")
for ent in doc.ents:
    print(ent.text, "->",ent.label_)


word_freq = Counter(filtered_tokens)

print("\nWord Frequency:")
for word, freq in word_freq.items():
    print(word,":",freq)

