import json

from openai import OpenAI

from tools.search import SEARCH_TOOL_SCHEMA, search_web

TOOLS_SCHEMA = [SEARCH_TOOL_SCHEMA]


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, system_prompt: str):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.messages = [{"role": "system", "content": system_prompt}]

    def ask(self, user_text: str, max_tool_rounds: int = 3) -> str:
        self.messages.append({"role": "user", "content": user_text})

        for _ in range(max_tool_rounds):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=self.messages,
                tools=TOOLS_SCHEMA,
                tool_choice="auto",
                temperature=0.7,
            )
            message = response.choices[0].message

            if message.tool_calls:
                self.messages.append(message.model_dump(exclude_none=True))
                for tool_call in message.tool_calls:
                    if tool_call.function.name == "search_google":
                        args = json.loads(tool_call.function.arguments or "{}")
                        result = search_web(args.get("query", ""))
                    else:
                        result = f"Không hỗ trợ công cụ: {tool_call.function.name}"
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )
                continue

            reply = message.content or ""
            self.messages.append({"role": "assistant", "content": reply})
            return reply

        return "Xin lỗi, tôi chưa tìm được câu trả lời phù hợp."
