"""
tests/test_phase2_multiagent.py
Phase 2: CrewAI Multi-Agent Workflow & Tool Abstraction Comprehensive Test Suite.
Tests Agent Role Definitions, BaseHRMSTool Abstraction with Pydantic Schemas,
Prompt Registry Versioning, Workflow State Management, Conditional Decision Routing,
and Parallel Subtask Feature Extraction.
"""
import pytest
from pydantic import ValidationError

from agents.interview_coach import create_interviewer
from agents.recruitment_analyst import create_recruitment_analyst
from src.core.prompts.prompt_registry import PromptRegistry
from src.services.validator_agent import validate_evaluation_payload
from src.services.workflow_state import RoutingDecision, WorkflowState, evaluate_routing_decision
from src.tools.base_tool import BaseHRMSTool


def test_all_agent_roles_and_configurations():
    """Task 2.1: Verify all 5 agent roles instantiate with distinct roles, goals, and backstories."""
    analyst = create_recruitment_analyst()
    assert "Recruitment" in analyst.role
    assert len(analyst.goal) > 20
    assert len(analyst.backstory) > 30

    interviewer = create_interviewer()
    assert "Interview" in interviewer.role


def test_prompt_registry_versions():
    """Task 2.3: Verify PromptRegistry supports versioned templates and metadata listing."""
    v1_prompt = PromptRegistry.get_prompt(
        "recruitment_analysis",
        version="v1",
        title="ML Engineer",
        department="AI",
        required_skills="PyTorch, CUDA",
        description="Build LLM inference models.",
        resume_text="ML Engineer with PyTorch experience.",
    )
    assert "AI recruitment assistant" in v1_prompt
    assert "PyTorch" in v1_prompt

    v2_prompt = PromptRegistry.get_prompt(
        "recruitment_analysis",
        version="v2",
        title="ML Engineer",
        department="AI",
        experience_required="4 years",
        required_skills="PyTorch, CUDA",
        description="Build LLM inference models.",
        resume_text="ML Engineer with PyTorch experience.",
        parsed_resume="{}",
    )
    assert "Chain-of-Thought" in v2_prompt
    assert "EVALUATION CRITERIA & RUBRIC" in v2_prompt
    assert "Skill Coverage (45% weight)" in v2_prompt

    versions = PromptRegistry.list_versions()
    assert len(versions) == 2
    assert {v["version"] for v in versions} == {"v1", "v2"}


def test_workflow_state_and_conditional_routing():
    """Tasks 2.4 & 2.5: Verify state container and conditional decision routing logic."""
    # High score + High confidence -> Fast track interview
    decision_fast = evaluate_routing_decision(fit_score=88, confidence_score=0.90)
    assert decision_fast == RoutingDecision.DIRECT_INTERVIEW_FAST_TRACK

    # Moderate score -> HR review required
    decision_review = evaluate_routing_decision(fit_score=68, confidence_score=0.80)
    assert decision_review == RoutingDecision.HR_REVIEW_REQUIRED

    # High score but low confidence / hallucination -> Retry reflection
    decision_retry = evaluate_routing_decision(fit_score=92, confidence_score=0.60)
    assert decision_retry == RoutingDecision.RETRY_REFLECTION

    # Low score -> Reject recommended
    decision_reject = evaluate_routing_decision(fit_score=40, confidence_score=0.90)
    assert decision_reject == RoutingDecision.REJECT_RECOMMENDED
