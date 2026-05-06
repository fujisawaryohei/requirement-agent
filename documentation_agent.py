from typing import Any, Optional

from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, StateGraph

from interview_state import InterviewState
from model.evaluation_result import EvaluationResult
from model.interview_result import InterviewResult
from model.persona import Personas
from node.information_evaluator import InformationEvaluator
from node.interview_conductor import InterviewConductor
from node.persona_generator import PersonaGenerator
from node.requirement_document_generator import RequirementsDocumentGenerator


class DocumentationAgent:
    def __init__(self, llm: ChatAnthropic, k: Optional[int] = None):
        self.personal_generator = PersonaGenerator(llm=llm, k=k)
        self.interview_conductor = InterviewConductor(llm=llm)
        self.information_evaluator = InformationEvaluator(llm=llm)
        self.requirements_generator = RequirementsDocumentGenerator(llm=llm)

        self.graph = self._create_graph()

    def run(self, user_request: str) -> str:
        initial_state = InterviewState(user_request=user_request)

        final_state = self.graph.invoke(initial_state)

        return final_state["requirement_doc"]

    def _create_graph(self) -> StateGraph:
        workflow = StateGraph(InterviewState)

        workflow.add_node("generate_personas", self._generate_personas)
        workflow.add_node("conduct_interviews", self._conduct_interviews)
        workflow.add_node("evaluate_information", self._evaluate_information)
        workflow.add_node("generate_requirements", self._generate_requirements)

        workflow.set_entry_point("generate_personas")
        workflow.add_edge("generate_personas", "conduct_interviews")
        workflow.add_edge("conduct_interviews", "evaluate_information")

        workflow.add_conditional_edges(
            "evaluate_information",
            lambda state: not state.is_information_sufficient and state.iteration < 5,
            {True: "generate_personas", False: "generate_requirements"},
        )

        workflow.add_edge("generate_requirements", END)
        return workflow.compile()

    def _generate_personas(self, state: InterviewState) -> dict[str, Any]:
        new_personas: Personas = self.personal_generator.run(state.user_request)

        return {
            "personas": new_personas.personas,
            "iteration": state.iteration + 1,
        }

    def _conduct_interviews(self, state: InterviewState) -> dict[str, Any]:
        new_interviews: InterviewResult = self.interview_conductor.run(
            state.user_request, state.personas[-5:]
        )

        return {"interviews": new_interviews.interviews}

    def _evaluate_information(self, state: InterviewState) -> dict[str, Any]:
        evaluation_result: EvaluationResult = self.information_evaluator.run(
            state.user_request, state.interviews
        )

        return {
            "is_information_sufficient": evaluation_result.is_sufficient,
        }

    def _generate_requirements(self, state: InterviewState) -> dict[str, Any]:
        requirement_doc: str = self.requirements_generator.run(
            state.user_request, state.interviews
        )

        return {"requirement_doc": requirement_doc}
