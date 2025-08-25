from dotenv import load_dotenv
from typing import TypedDict , Annotated
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import add_messages
from langchain.chat_models import init_chat_model

load_dotenv()





llm = init_chat_model("google_genai:gemini-2.0-flash", temperature=0.7)

class State(TypedDict):
    messages: Annotated[list, add_messages]

def chartbot(state: State) -> str:
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(State)

builder.add_node("chartbot_node", chartbot)

builder.add_edge(START, "chartbot_node")
builder.add_edge("chartbot_node", END)

graph = builder.compile()

messages = {"messages": [{"role": "user", "content": "who invented light? only name "}]}
response = graph.invoke(messages)

# ---- Chat loop ----
state = None
while True:
    in_message = input("You: ")
    if in_message.lower() in {"quit", "exit"}:
        break

    if state is None:
        state = {"messages": [{"role": "user", "content": in_message}]}
    else:
        state["messages"].append({"role": "user", "content": in_message})

    state = graph.invoke(state)  # send state to graph
    print("Bot:", state["messages"][-1].content)

