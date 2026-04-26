from transformers import pipeline

# Load model once
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")


def summarize_text(text, max_length=150, min_length=50):
    if not text.strip():
        return "No text provided."

    # Limit very long text
    text = text[:3000]

    summary = summarizer(
        text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False
    )

    return summary[0]["summary_text"]


if __name__ == "__main__":
    passage = """
    Artificial Intelligence (AI) is transforming industries by enabling machines to learn from data,
    adapt to new inputs, and perform human-like tasks. AI applications include natural language processing,
    computer vision, and robotics. Companies are increasingly using AI to improve efficiency, reduce costs,
    and create innovative products. However, concerns around ethics, bias, and job displacement continue
    to be topics of discussion as AI technology advances.
    """

    print("Original Text:")
    print(passage)

    print("\nSummarized Text:")
    print(summarize_text(passage))