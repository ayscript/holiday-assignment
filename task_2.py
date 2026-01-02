import os
from typing import Literal
from dotenv import load_dotenv

from langgraph.graph import START, END, StateGraph, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# Import from the new 'ddgs' package
from ddgs import DDGS

# 1. Setup Environment
load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

# 2. Define Tools

@tool
def weather_tool(city: str) -> str:
    """
    Get current weather for a specific city.
    """
    # Simulated data for demo
    weather_data = {
        "lagos": "32°C, Sunny and humid",
        "london": "15°C, Rainy and cloudy",
        "new york": "22°C, Partly cloudy",
    }
    return weather_data.get(city.lower().strip(), f"Weather data not available for {city}.")

@tool
def dictionary_tool(word: str) -> str:
    """
    Look up definitions of words.
    """
    definitions = {
        "agent": "A system that perceives its environment and takes actions.",
        "rag": "Retrieval-Augmented Generation.",
    }
    return definitions.get(word.lower().strip(), f"Definition for '{word}' not found.")

@tool
def web_search_tool(query: str) -> str:
    """
    Search the web for LATEST information, news, or current events.
    Use this for questions about recent events or specific facts.
    """
    try:
        # FIX: Added timelimit='w' (Past Week) to get fresh results
        # Options: 'd' (day), 'w' (week), 'm' (month), 'y' (year)
        results = DDGS().text(query, max_results=3, timelimit='w')
        
        results_list = list(results)
        
        if not results_list:
            return "No recent search results found."
        
        formatted_results = "\n".join([f"- {r['title']}: {r['body']}" for r in results_list])
        return f"Latest Web Search Results for '{query}':\n{formatted_results}"
    except Exception as e:
        return f"Error performing search: {str(e)}"

# 3. Bind Tools & Build Graph
tools = [weather_tool, dictionary_tool, web_search_tool]
llm_with_tools = llm.bind_tools(tools)

# System prompt
sys_msg = SystemMessage(content="""You are a helpful assistant equipped with tools.
- Use 'weather_tool' for weather.
- Use 'dictionary_tool' for definitions.
- Use 'web_search_tool' for news and current events.
- If the user greets you, answer directly.
""")

def assistant_node(state: MessagesState) -> dict:
    messages = [sys_msg] + state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return "__end__"

# Graph Construction
builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant_node)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", should_continue, {"tools": "tools", "__end__": END})
builder.add_edge("tools", "assistant")

memory = MemorySaver()
agent = builder.compile(checkpointer=memory)

print("✅ Agent updated with FRESH search results! Starting chat...")

# 4. Interactive Loop
def interactive_chat():
    print("\n--- Interactive Agent (Type 'q' to quit) ---")
    config = {"configurable": {"thread_id": "user_fresh_session"}}
    
    while True:
        try:
            user_input = input("\n👤 User: ").strip()
            if user_input.lower() in ["q", "exit", "quit"]:
                print("👋 Goodbye!")
                break
            if not user_input: continue
                
            result = agent.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
            
            # Show tool usage
            for msg in result["messages"]:
                if hasattr(msg, 'tool_calls') and msg.tool_calls:
                    print(f"   ⚙️ (Agent used tool: {msg.tool_calls[0]['name']})")
            
            print(f"🤖 Agent: {result['messages'][-1].content}")
            
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    interactive_chat()