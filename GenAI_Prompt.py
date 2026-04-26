import gensim.downloader as api
import random
from groq import Groq

# Load pre-trained word vectors
word_vectors = api.load("glove-wiki-gigaword-50")  # 50D GloVe vectors

# Groq API Key
GROQ_API_KEY = "KEY"

client = Groq(api_key="GROQ_API_KEY")

def get_similar_words(word, top_n=3):
    """Retrieve similar words using word embeddings"""
    try:
        similar_words = word_vectors.most_similar(word, topn=top_n) # type: ignore
        return [w[0] for w in similar_words]
    except KeyError:
        return []  # Word not found in embeddings

def enrich_prompt(prompt):
    """Replace key words in the prompt with similar words to enhance richness"""
    words = prompt.split()
    enriched_words = []

    for word in words:
        similar_words = get_similar_words(word)
        if similar_words:
            enriched_words.append(random.choice(similar_words))
        else:
            enriched_words.append(word)

    return " ".join(enriched_words)

def generate_response(prompt):
    """Generate response using Groq API"""
    
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model="llama-3.3-70b-versatile"
    )

    return chat_completion.choices[0].message.content

while True:
    # Example promptzzz
    original_prompt = input("Ask a question: ")

    # Enrich the prompt
    enriched_prompt = enrich_prompt(original_prompt)

    # Generate responses
    original_response = generate_response(original_prompt)
    enriched_response = generate_response(enriched_prompt)
    if original_prompt == "q":
        break

    # Print results
    print("Original Prompt: ", original_prompt)
    print("Enriched Prompt: ", enriched_prompt)
    print("\nGenerated Response for Original Prompt:\n", original_response)
    print("\nGenerated Response for Enriched Prompt:\n", enriched_response)
