from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

from model.persona import Personas


class PersonaGenerator:
    def __init__(self, llm: ChatAnthropic, k: int | None = None):
        self.llm = llm
        self.k = k or 5

    def run(self, user_request: str) -> Personas:
        prompts = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "あなたはユーザーインタビュー用の多様なペルソナを作成する専門家です。",
                ),
                (
                    "human",
                    "以下のユーザーリクエストに関するインタビュー用に、{k}人の多様なペルソナを生成してください。\n\n"
                    "ユーザーリクエスト: {user_request}\n\n"
                    "各ペルソナには名前と簡単な背景を含めてください。年齢、性別、職業、技術的専門知識において多様性を確保してください。",
                ),
            ]
        )

        chain = prompts | self.llm.with_structured_output(Personas)
        return chain.invoke({"user_request": user_request, "k": self.k})
