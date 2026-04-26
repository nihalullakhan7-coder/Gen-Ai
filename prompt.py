from groq import Groq

# Create client using Groq API key
client = Groq(api_key="GROQ_API_KEY")


# Zero-Shot Prompting
def zero_shot_prompt():
    print("\nZERO SHOT PROMPTING")

    prompt = "Classify the sentiment of the following sentence as Positive or Negative: 'The product quality is amazing and I love it.'"

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("Prompt:", prompt)
    print("Response:", response.choices[0].message.content)


# One-Shot Prompting
def one_shot_prompt():
    print("\nONE SHOT PROMPTING")

    prompt = """
Example:
Sentence: I love this phone
Sentiment: Positive

Now classify:
Sentence: This laptop is very slow
Sentiment:
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("Prompt:", prompt)
    print("Response:", response.choices[0].message.content)


# Few-Shot Prompting
def few_shot_prompt():
    print("\nFEW SHOT PROMPTING")

    prompt = """
Sentence: I love this product
Sentiment: Positive

Sentence: This service is terrible
Sentiment: Negative

Sentence: The experience was wonderful
Sentiment: Positive

Now classify:
Sentence: The food was awful
Sentiment:
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    print("Prompt:", prompt)
    print("Response:", response.choices[0].message.content)


# Main Program
def main():
    print("PROMPT ENGINEERING APPLICATION USING LLM (Groq)")

    zero_shot_prompt()
    one_shot_prompt()
    few_shot_prompt()


main()