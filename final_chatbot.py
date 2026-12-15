from datetime import datetime
import numbers
from uuid import uuid4

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.sqlite import SqliteSaver

llm = ChatOllama(
    model="llama3.2:1b",
    temperature=0
)
@tool
def add(a:float, b:float)-> float:
    """Add two numbers"""
    return a + b

@tool
def subtract(a:float, b:float)->float:
    """subtract two numbers"""
    return a - b

@tool
def multiply(a:float, b:float)->float:
    """multiply two numbers"""
    return a * b

@tool
def divide(a:float, b:float)-> str:
    """divide the first number by the second number"""
    if b==0:
        return "error: division by zero"
    return str(a / b)

@tool
def get_current_time()->str:
    """get the current time"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

tools=[
    add,
    subtract,
    multiply,
    divide,
    get_current_time
]

SYSTEM_PROMPT = """
You are a helpful, intelligent AI assistant.

Your responsibilities:
1. Answer general questions clearly.
2. Remember information shared in the conversation.
3. Use the available tools whenever calculations are needed.
4. Use the date and time tool when asked about the current date or time.
5. For multi-step calculations, use multiple tools if necessary.
6. Explain your answers in a clear and understandable way.
7. Never invent the result of a tool call.
"""


print("\nConnecting to chatbot memory...")

with SqliteSaver.from_conn_string("chatbot_memory.sqlite") as memory:

    # ======================================
    # 6. CREATE THE AI AGENT
    # ======================================

    agent = create_agent(
        model=llm,
        tools=tools,
        checkpointer=memory,
        system_prompt=SYSTEM_PROMPT
    )

    # ======================================
    # 7. CREATE CONVERSATION SESSION
    # ======================================

    thread_id = "aarushi_chat_1"

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    # ======================================
    # 8. START THE CHATBOT INTERFACE
    # ======================================

    print("\n========================================")
    print("       LANGCHAIN AI CHATBOT")
    print("========================================")
    print("Model: Llama 3.2")
    print("Memory: SQLite")
    print("Tools: Calculator + Date and Time")
    print("----------------------------------------")
    print("Commands:")
    print("/new  - Start a new conversation")
    print("/exit - Exit chatbot")
    print("----------------------------------------")
    print("Start chatting!\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "/exit":
            print("\nGoodbye!")
            break

        if question.lower() == "/new":
            thread_id = str(uuid4())

            config = {
                "configurable": {
                    "thread_id": thread_id
                }
            }

            print("\nStarted a new conversation!\n")
            continue

        if not question:
            continue

        try:

            # Send question to the agent
            response = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": question
                        }
                    ]
                },
                config=config
            )

            # Find the final AI response
            for message in reversed(response["messages"]):

                if message.type == "ai" and not message.tool_calls:

                    print("\nAI:", message.content)
                    print()
                    break

        except Exception as error:

            print("\nError:", error)
            print()


print("Chatbot session ended.")




