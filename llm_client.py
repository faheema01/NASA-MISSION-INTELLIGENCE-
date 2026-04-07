from typing import Dict, List
from openai import OpenAI

def generate_response(openai_key: str, user_message: str, context: str, 
                     conversation_history: List[Dict], model: str = "gpt-3.5-turbo") -> str:
    """Generate response using OpenAI with context"""

    # TODO: Define system prompt
    # TODO: Set context in messages
    # TODO: Add chat history
    # TODO: Creaet OpenAI Client
    # TODO: Send request to OpenAI
    # TODO: Return response
    # 1. System prompt — grounds the model in retrieved context only
    system_prompt = (
        "You are a knowledgeable NASA research assistant. "
        "Answer the user's question using ONLY the context provided below. "
        "If the context does not contain enough information, say so honestly — "
        "do not make up facts.\n\n"
        f"CONTEXT:\n{context}"
    )

    # 2. Build the messages list OpenAI expects
    messages = [{"role": "system", "content": system_prompt}]

    # 3. Append prior conversation turns so the model has memory
    messages.extend(conversation_history)

    # 4. Append the current user question
    messages.append({"role": "user", "content": user_message})

    # 5. Create client and call the API
    client = OpenAI(api_key=openai_key)

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.3,  # low temp for factual, grounded answers
    )

    # 6. Return the generated text
    return response.choices[0].message.content


