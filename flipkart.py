from langchain_tavily import TavilySearchResults
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import os
import webbrowser


# -------------------------------------------------
# 2. INITIALIZE LLM + SEARCH
# -------------------------------------------------
llm = ChatOpenAI(model="gpt-4o")
search = TavilySearchResults(max_results=5)

# -------------------------------------------------
# 3. HELPER: CHOOSE WHICH URL TO OPEN
# -------------------------------------------------
def choose_url_with_ai(user_query: str, results: list) -> str | None:
    if not results:
        return None

    text_results = "\n".join(
        [f"{i+1}. {r['title']} - {r['url']}" for i, r in enumerate(results)]
    )

    prompt = f"""
You are a helper that picks the best link to open in a browser.

User command:
{user_query}

Here are the search results:
{text_results}

Rules:
- Pick exactly ONE url from the list.
- Return ONLY the url, nothing else.
"""

    response = llm.invoke([HumanMessage(content=prompt)])
    url = response.content.strip()

    if not url.startswith("http"):
        return None
    return url

# -------------------------------------------------
# 4. MAIN LOOP
# -------------------------------------------------
def main():
    print("🧠 Simple AI Web Browser Helper")
    print("Type 'exit' to quit.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ["exit", "quit", "q"]:
            print("Bye! 👋")
            break

        if not user_input:
            continue

        try:
            raw = search.invoke({"query": user_input})
        except Exception as e:
            print("❌ Search Error:", e)
            continue

        results = raw.get("results", []) if isinstance(raw, dict) else []

        if not results:
            print("No results found.")
            continue

        url_to_open = choose_url_with_ai(user_input, results)

        if not url_to_open:
            print("❌ Could not decide best URL.")
            continue

        print(f"🌐 Opening: {url_to_open}")
        webbrowser.open(url_to_open)

if __name__ == "__main__":
    main()
