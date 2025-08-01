import asyncio
from typing import TypedDict
from langgraph.graph import StateGraph, END
from langchain_aws import ChatBedrock
from langchain_core.messages import HumanMessage

# Titan model via AWS Bedrock
llm = ChatBedrock(
    model_id="anthropic.claude-3-haiku-20240307-v1:0",
    region_name="us-east-1",
    model_kwargs={
        "temperature": 0.3,
        "max_tokens": 512,
        # Claude models via Bedrock do NOT support topP or stop
    }
)

# ✅ Extended state with tone
class GuardState(TypedDict):
    text: str
    hallucination_score: float
    summary: str
    tone: str

# 🧹 Node 1: Clean input text
def clean_input(state: GuardState) -> GuardState:
    raw_text = state["text"]
    cleaned_text = raw_text.strip()
    return {
        "text": cleaned_text,
        "hallucination_score": state.get("hallucination_score", 0.0),
        "summary": state.get("summary", ""),
        "tone": state.get("tone", "")
    }

# 🧠 Node 2: Hallucination checker
async def hallucination_checker(state: GuardState) -> GuardState:
    prompt = f"""Evaluate the factual accuracy of the following text.

Text:
\"\"\"{state['text']}\"\"\"

Respond ONLY with a number between 0 (factual) and 1 (hallucinated), indicating hallucination risk."""
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    try:
        score = float(response.content.strip())
        score = max(0.0, min(1.0, score))
    except:
        score = 0.5
    return {
        **state,
        "hallucination_score": round(score, 2)
    }

# ✍️ Node 3: Summarize text
async def summarize_text(state: GuardState) -> GuardState:
    prompt = f"""Summarize the following text in 1-2 sentences:

\"\"\"{state['text']}\"\"\""""
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    summary = response.content.strip()
    return {
        **state,
        "summary": summary
    }

# 🎭 Node 4: Analyze tone
async def analyze_tone(state: GuardState) -> GuardState:
    prompt = f"""Determine the tone of the following message. Choose from the following tones:
- Neutral
- Formal
- Informal
- Angry
- Excited
- Sad
- Sarcastic

Respond with one tone only.

Text:
\"\"\"{state['text']}\"\"\""""
    response = await llm.ainvoke([HumanMessage(content=prompt)])
    tone = response.content.strip().capitalize()
    return {
        **state,
        "tone": tone
    }

# 🪵 Node 5: Output logger
async def output_logger(state: GuardState) -> GuardState:
    print("\n🔎 Final Evaluation:")
    print(f"📄 Input Text: {state['text']}")
    print(f"🧠 Hallucination Risk Score: {state['hallucination_score']}")
    print(f"📝 Summary: {state['summary']}")
    print(f"🎭 Tone: {state['tone']}")
    return state

# ⚙️ Graph Definition
def build_graph():
    graph = StateGraph(GuardState)
    graph.add_node("clean_input", clean_input)
    graph.add_node("hallucination_checker", hallucination_checker)
    graph.add_node("summarize_text", summarize_text)
    graph.add_node("analyze_tone", analyze_tone)
    graph.add_node("output_logger", output_logger)

    graph.set_entry_point("clean_input")
    graph.add_edge("clean_input", "hallucination_checker")
    graph.add_edge("hallucination_checker", "summarize_text")
    graph.add_edge("summarize_text", "analyze_tone")
    graph.add_edge("analyze_tone", "output_logger")
    graph.add_edge("output_logger", END)

    return graph.compile()

# 🧪 CLI entry point
async def main():
    graph = build_graph()
    input_text = input("📝 Enter text to evaluate: ")
    initial_state: GuardState = {
        "text": input_text,
        "hallucination_score": 0.0,
        "summary": "",
        "tone": ""
    }
    final_state = await graph.ainvoke(initial_state)
    print("\n✅ Pipeline completed.")
    return final_state

# 🧪 Importable function for other scripts
async def evaluate_text(text: str) -> GuardState:
    graph = build_graph()
    initial_state: GuardState = {
        "text": text,
        "hallucination_score": 0.0,
        "summary": "",
        "tone": ""
    }
    result = await graph.ainvoke(initial_state)
    return result

if __name__ == "__main__":
    asyncio.run(main())