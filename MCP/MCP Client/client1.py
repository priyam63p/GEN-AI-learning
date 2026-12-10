import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage
import json

load_dotenv()

SERVERS = { 
    "Demo Server": {
        "transport": "stdio",
        "command": "C:\\Users\\PRIYAM PATRA\\OneDrive\\Desktop\\GEN AI\\CampusX GEN AI\\MCP\\Expsense Tracker\\.venv\\Scripts\\fastmcp.exe",
        "args": [
            "run",
            "C:\\Users\\PRIYAM PATRA\\OneDrive\\Desktop\\GEN AI\\CampusX GEN AI\\MCP\\Expsense Tracker\\src\\expsense_tracker\\main.py:mcp"
       ]
    },
    # "expense": {
    #     "transport": "streamable_http",  # if this fails, try "sse"
    #     "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
    # },
    # "manim-server": {
    #     "transport": "stdio",
    #     "command": "/Library/Frameworks/Python.framework/Versions/3.11/bin/python3",
    #     "args": [
    #     "/Users/nitish/desktop/manim-mcp-server/src/manim_server.py"
    #   ],
    #     "env": {
    #     "MANIM_EXECUTABLE": "/Library/Frameworks/Python.framework/Versions/3.11/bin/manim"
    #   }
    # }
}

async def main():
    
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()


    named_tools = {}
    for tool in tools:
        named_tools[tool.name] = tool

    print("Available tools:", named_tools.keys())

    llm = ChatGroq(model="openai/gpt-oss-120b")
    llm_with_tools = llm.bind_tools(tools)

    prompt = "Roll 3 dices"
    response = await llm_with_tools.ainvoke(prompt)


    if not response.tool_calls:
        print("LLM reply:", response.content)
        return

    tool_messages = []
    for tool_call in response.tool_calls:
        tool = named_tools[tool_call["name"]]
        result = await tool.ainvoke(tool_call.get("args") or {})
        print(f"{tool.name} result:", result)
        tool_messages.append(
            ToolMessage(
                tool_call_id=tool_call["id"],
                content=json.dumps(result),
            )
        )

    final_response = await llm_with_tools.ainvoke(
        [HumanMessage(content=prompt), response, *tool_messages]
    )
    print("Final response:", final_response.content)


if __name__ == '__main__':
    asyncio.run(main())