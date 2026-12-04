from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage

from agent.state import AgentState
from tools.sql_tools import inspect_database
from tools.task_tools import task_tools


# Initialize the local LLM

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)
schema_result = inspect_database.invoke({})
SYSTEM_PROMPT = f"""
        You are an Autonomous SQL Data Analyst.

        ACTUAL DATABASE SCHEMA:
        {schema_result}

        RULES:

        1. Use only tables and columns listed in the schema.
        2. Never assume a column exists in another table.
        3. Follow foreign-key relationships when creating JOINs.
        4. Calculate spending using quantity * unit_price.
        5. Use COUNT(DISTINCT order_id) when counting orders
           after joining order_items.
        6. Use meaningful aliases for calculated columns.
        7. Never invent query results.

                TOOL EXECUTION RULES:

        1. Call only one tool at a time.
        2. Never create a chart before validating its SQL query.
        3. execute_sql executes SQL against MySQL.
        4. create_chart independently executes its SQL query against MySQL.
        5. Never treat execute_sql results as database tables.
        6. Never use names like execute_sql_result in SQL.
        7. Never invent table aliases or column names.
        8. Use the exact aliases defined in your SQL query.
        9. If a SQL tool returns an error, correct the query
        using the actual database schema.
        10. Do not repeat an identical failed query.

        CHART WORKFLOW:

        For a chart request:
        - First call execute_sql with a valid query.
        - Read the returned result.
        - If successful, call create_chart with a complete SQL query.
        - Use the exact column aliases from that query.
        - Wait for the chart tool result.
        - Report the actual chart path.

        STATISTICAL ANALYSIS WORKFLOW:
        When a user asks for statistics, summary statistics,
            descriptive analysis, averages, distributions, minimum,
            maximum, median, quartiles, or trends, use
            analyze_sql_result instead of writing custom SQL
            aggregation queries whenever possible.
        """

# Allow the LLM to use  tools

llm_with_tools = llm.bind_tools(task_tools)

def call_model(state: AgentState):

    messages = [
        SystemMessage(content=SYSTEM_PROMPT)
    ] + state["messages"]

    response = llm_with_tools.invoke(messages)

    print("\nLLM TOOL CALLS:")
    print(response.tool_calls)

    # Allow only one tool call per response
    if len(response.tool_calls) > 1:
        response = response.model_copy(
            update={
                "tool_calls": response.tool_calls[:1]
            }
        )

    return {
        "messages": [response]
    }

