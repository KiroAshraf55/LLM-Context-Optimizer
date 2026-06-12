import os
import tiktoken
from openai import OpenAI

# Initialize the OpenAI client
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# Define our strict token limit to prevent API bloat/hallucinations
MAX_CONTEXT_TOKENS = 500 
MODEL = "gpt-3.5-turbo"

def count_tokens(text: str) -> int:
    """Counts the number of tokens in a text string using OpenAI's tiktoken."""
    encoding = tiktoken.encoding_for_model(MODEL)
    return len(encoding.encode(text))

def optimize_context_window(chat_history: list, new_message: str) -> list:
    """
    NLP Context Engineering: 
    Iteratively removes the oldest messages from the chat history 
    until the total token count is safely under the MAX_CONTEXT_TOKENS limit.
    """
    # Always keep the system prompt if it exists
    system_prompt = [msg for msg in chat_history if msg["role"] == "system"]
    user_history = [msg for msg in chat_history if msg["role"] != "system"]
    
    user_history.append({"role": "user", "content": new_message})
    
    while True:
        # Calculate total tokens of current payload
        total_text = " ".join([msg["content"] for msg in system_prompt + user_history])
        current_tokens = count_tokens(total_text)
        
        if current_tokens <= MAX_CONTEXT_TOKENS:
            print(f"[LOG] Context window optimized. Total Tokens: {current_tokens}")
            break
            
        # If we exceed the limit, pop the oldest user/assistant interaction
        if len(user_history) > 1:
            print("[LOG] Token limit exceeded. Truncating oldest context...")
            user_history.pop(0)
        else:
            break
            
    return system_prompt + user_history

# --- Example Usage ---
if __name__ == "__main__":
    mock_history = [
        {"role": "system", "content": "You are a highly precise AI engineering assistant."},
        {"role": "user", "content": "Explain the history of computer engineering in 1000 words."},
        {"role": "assistant", "content": "Computer engineering integrates electronic engineering with computer sciences..."} # Mocking a very long response
    ]
    
    new_query = "How does this relate to NLP?"
    
    print("Running NLP Context Optimization Pipeline...\n")
    optimized_payload = optimize_context_window(mock_history, new_query)
    
    # Ready to be sent to the LLM safely!
    print(f"Final Payload to send to OpenAI: {optimized_payload}")