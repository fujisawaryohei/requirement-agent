from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate

from model.evaluation_result import EvaluationResult
from model.interview import Interview


class InformationEvaluator:
    def __init__(self, llm: ChatAnthropic):
        self.llm = llm

    def run(self, user_request: str, interviews: list[Interview]) -> EvaluationResult:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "あなたは包括的な要件文書を作成するための情報の十分性を評価する専門家です。",
                ),
                (
                    "human",
                    "以下のユーザーリクエストとインタビュー結果に基づいて、包括的な要件文書を作成するのに十分な情報が集まったかどうかを 判断してください。\n\n"
                    "ユーザーリクエスト: {user_request}\n\n"
                    "インタビュー結果:\n{interview_result}",
                ),
            ]
        )

        chain = prompt | self.llm.with_structured_output(EvaluationResult)

        return chain.invoke(
            {
                "user_request": user_request,
                "interview_result": "\n".join(
                    f"ペルソナ: {i.persona.name} - {i.persona.background}\n"
                    f"質問: {i.question}\n回答: {i.answer}"
                    for i in interviews
                ),
            }
        )
