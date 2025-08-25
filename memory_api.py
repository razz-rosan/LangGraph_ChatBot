from langchain.chat_models import init_chat_model
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langchain_core.tools import tool, ToolException
from langgraph.prebuilt import ToolNode, tools_condition
from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver

import os
import requests
from tenacity import retry, stop_after_attempt, wait_exponential_jitter


# -------------------------------------------------------------------
# 1. Load environment variables (make sure .env has ALPHAVANTAGE_API_KEY)
# -------------------------------------------------------------------
load_dotenv()
memory = MemorySaver()


# -------------------------------------------------------------------
# 2. Define State (chat history)
# -------------------------------------------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]


# -------------------------------------------------------------------
# 3. HTTP helper with retries + timeout
# -------------------------------------------------------------------
DEFAULT_TIMEOUT = 10

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(1, 3))
def get_json(url: str, params: dict | None = None, headers: dict | None = None) -> dict:
    resp = requests.get(url, params=params, headers=headers, timeout=DEFAULT_TIMEOUT)
    resp.raise_for_status()
    return resp.json()


# -------------------------------------------------------------------
# 4. Stock price tool (real Alpha Vantage API)
# -------------------------------------------------------------------
@tool
def get_stock_price(symbol: str) -> dict:
    """
    Return the current price for a stock symbol using Alpha Vantage API.
    Output: {"symbol": "...", "price": float, "currency": "USD", "source": "AlphaVantage"}
    """
    api_key = os.getenv("ALPHAVANTAGE_API_KEY", "")
    if not api_key:
        raise ToolException("Missing ALPHAVANTAGE_API_KEY in environment.")

    url = "https://www.alphavantage.co/query"
    params = {"function": "GLOBAL_QUOTE", "symbol": symbol, "apikey": api_key}

    try:
        data = get_json(url, params=params)
    except Exception as e:
        raise ToolException(f"API request failed for {symbol}: {e}")

    # Alpha Vantage response structure
    quote = (data.get("Global Quote") or data.get("GlobalQuote") or {})
    price_str = quote.get("05. price") or quote.get("price")

    try:
        price = float(price_str)
    except (TypeError, ValueError):
        raise ToolException(f"Price not found/parsable for symbol={symbol}. Raw: {data}")

    return {
        "symbol": symbol.upper(),
        "price": price,
        "currency": "USD",
        "source": "AlphaVantage"
    }


# -------------------------------------------------------------------
# 5. LLM with tools
# -------------------------------------------------------------------
tools = [get_stock_price]
llm = init_chat_model("google_genai:gemini-2.0-flash")
llm_with_tools = llm.bind_tools(tools)


# -------------------------------------------------------------------
# 6. Chatbot node (LLM reasoning + tool calls)
# -------------------------------------------------------------------
def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}


# -------------------------------------------------------------------
# 7. Graph building
# -------------------------------------------------------------------
builder = StateGraph(State)

builder.add_node(chatbot)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)
builder.add_edge("tools", "chatbot")

graph = builder.compile(checkpointer=memory)


# -------------------------------------------------------------------
# Interactive Chat Loop
# -------------------------------------------------------------------

def chat_loop(thread_id: str = "1"):
    print("💬 Chatbot ready! Type 'exit' to quit.\n")

    config = {"configurable": {"thread_id": thread_id}}

    while True:
        user_input = input("You: ")
        if user_input.lower().strip() in ["exit", "quit", "q"]:
            print("👋 Bye!")
            break

        # send message into the graph
        state = graph.invoke({"messages": [{"role": "user", "content": user_input}]}, config=config)

        # print LLM’s latest reply
        reply = state["messages"][-1].content
        print(f"Bot: {reply}\n")


# -------------------------------------------------------------------
# Run main
# -------------------------------------------------------------------
if __name__ == "__main__":
    chat_loop("stocks-1")