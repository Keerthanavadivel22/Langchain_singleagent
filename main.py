from langchain_core.messages import HumanMessage

from agent.graph import agent_graph


def main():

    print("SQL Autonomous Data Analyst")
    print("Type 'exit' to stop")
    print("Ask questions about your database and request charts.")
    print("="*60)
    while True:

        question = input("\nYou: ")

        if question.lower() == "exit":
            break
        
        result = agent_graph.invoke({
            "messages": [
                HumanMessage(content=question)
            ]
        })

        for message in result["messages"]:

            if message.type == "tool":
                print(f"\n[TOOL: {message.name}]")
                print(message.content)

            elif message.type == "ai" and message.tool_calls:
                print("\n[LLM TOOL CALLS]")
                print(message.tool_calls)

        final_message = result["messages"][-1]

        print("\nAssistant:")
        print(final_message.content)
        print("="*60)


if __name__ == "__main__":
    main()