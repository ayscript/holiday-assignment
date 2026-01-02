import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import START, END, StateGraph, MessagesState
from langgraph.checkpoint.memory import MemorySaver


load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)


system_prompt = SystemMessage(
    content="""
    You are a helpful customer support representative for a tech store.
    You help users troubleshoot issues politely and remember details they provide.
    """
)


def support_agent_node(state: MessagesState):
    messages = [system_prompt] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


builder = StateGraph(MessagesState)

builder.add_node("agent", support_agent_node)
builder.add_edge(START, "agent")
builder.add_edge("agent", END)


memory = MemorySaver()
graph = builder.compile(checkpointer=memory)


def run_interactive_support():
    print("--- Customer Support Bot (Type 'quit' to exit) ---")

    config = {"configurable": {"thread_id": "support-ticket-001"}}

    while True:
        user_input = input("\nUser: ")

        if user_input.lower() in ["q", "quit", "exit"]:
            print("Bot: Goodbye! Have a great day.")
            break

        result = graph.invoke(
            {"messages": [HumanMessage(content=user_input)]}, config=config
        )

        bot_response = result["messages"][-1].content
        print(f"Bot: {bot_response}")


if __name__ == "__main__":
    run_interactive_support()
