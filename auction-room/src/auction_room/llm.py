import os
from dotenv import load_dotenv
from ollama import chat as ollama_chat

load_dotenv()
MODEL = os.environ["LLM_MODEL"]
# Context window. 8192 fits the longest prompts (system prompt + tools + shortlist, ~3.5k tokens,
# plus the conversation). Its KV cache costs graphics memory: if the model spills onto the CPU
# (`ollama ps` shows a CPU/GPU split), answers get 10x slower. Override in .env to experiment.
NUM_CTX = int(os.environ.get("LLM_NUM_CTX", 8192))
KEEP_ALIVE = os.environ.get("LLM_KEEP_ALIVE", "2h")   # Ollama unloads after 5 idle minutes by default

def chat(messages, think=False, stream=False, schema=None, temperature=0.2, tools=None):
    """Single entry point for every model call in Auction Room."""
    return ollama_chat(
        model=MODEL,
        messages=messages,
        think=think,
        stream=stream,
        format=schema,
        options={"temperature": temperature, "num_ctx": NUM_CTX},
        tools=tools,
        keep_alive=KEEP_ALIVE,
    )