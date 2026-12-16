import ollama

response = ollama.chat(
    model='gemma4:e2b',  # Replace with your local model name
    messages=[
        {
            'role': 'user',
            'content': 'Explain RAG in two simple sentences.',
        },
    ]
)

print(response['message']['content'])