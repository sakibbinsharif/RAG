from urllib import response

import ollama


def call_Chat(question: str):
    """Function to check chat response from the Ollama model.
    Args:
        question (str): The question to ask the model.
    Returns:
        str: The response from the model."""
    
    response = ollama.chat(
        model='gemma4:e2b',  # Replace with your local model name
        messages=[
            {
                'role': 'user',
                'content': question,
            },
        ]
    )
    return response['message']['content']


def call_Embed(texts: list):
    """Function to check embeddings from the Ollama model.
    Args:
        texts (list): A list of texts to generate embeddings for.
    Returns:
        list: A list of embeddings."""
    
    response = ollama.embed(
        model="embeddinggemma",
        input=texts
    )

    embeddings = response["embeddings"]
    return embeddings


def LLMCheck(chatQuestion):
    answer = call_Chat(chatQuestion)
    print(f"Question: {chatQuestion}")
    print(f"Answer: {answer}")

def EmbeddingCheck(originalTexts):
    embeddedTexts = call_Embed(originalTexts)
    for i, em in enumerate(embeddedTexts):
        print(f"Text: {originalTexts[i]}")
        print(f"Embedding: {em}")
        print(f"Dimensions: {len(em)}")
        print("-" * 50)

#LLMCheck("What is RAG in simple terms?") 
EmbeddingCheck(["cat", "dog", "fish"])   