import json
import logging

import litellm

from src.ai.guardrails import PROMPT_RULES, as_data, redact
from src.ai.output import MockInterviewSummary, parse_model
from src.services.llm_router import get_completion_model

logger = logging.getLogger(__name__)

def generate_mock_interview_summary(
    transcript: list[dict],
    role: str,
    difficulty: int,
    average_score: float,
    resume_context: dict
) -> dict | None:
    """A structured, candidate-facing summary from one AI call, or None if the AI could not produce a valid one.

    There is no canned fallback: stock feedback would read as if it were about this candidate.
    """
    
    # Format the transcript into a readable string
    chat_log = ""
    for msg in transcript:
        r = "Interviewer" if msg.get("role") == "ai" else ("Candidate" if msg.get("role") == "user" else "System")
        if r in ["Interviewer", "Candidate"]:
            chat_log += f"{r}: {msg.get('content', '')}\n\n"

    system_prompt = f"""
You are an expert technical recruiter and interview coach.
Analyze the provided MOCK INTERVIEW TRANSCRIPT.
Role: {role}
Difficulty Level: {difficulty}/10
Candidate Average Score: {average_score:.1f}/10

{PROMPT_RULES}

CANDIDATE RESUME CONTEXT:
{as_data(redact(json.dumps(resume_context, indent=2)), 'resume')}

Generate a candidate-facing, constructive, and actionable summary of their performance.

STRICT INSTRUCTIONS:
- Return ONLY valid JSON matching the exact schema below.
- Do not output markdown code blocks wrapping the JSON.
- Ensure all arrays have at least 2 specific items based on the actual transcript.
- Avoid generic advice; quote or refer to specific answers given by the candidate.

REQUIRED JSON SCHEMA:
{{
  "overall_assessment": "1-2 paragraphs summarizing the performance",
  "communication_feedback": "1 paragraph on structure, clarity, and conciseness",
  "technical_feedback": "1 paragraph on technical depth and accuracy",
  "key_strengths": ["string"],
  "key_weaknesses": ["string"],
  "improvement_recommendations": ["string"],
  "suggested_next_topics": ["string"]
}}
"""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"INTERVIEW TRANSCRIPT:\n{as_data(redact(chat_log), 'transcript')}"}
    ]

    try:
        response = litellm.completion(
            model=get_completion_model(),
            messages=messages,
            response_format={"type": "json_object"},
            temperature=0.3,
            max_tokens=1500,
            timeout=60,
        )
    except Exception as exc:  # noqa: BLE001 - the caller shows an honest "unavailable" message
        logger.warning("Mock interview summary failed: %s", type(exc).__name__)
        return None
    summary = parse_model(response.choices[0].message.content, MockInterviewSummary, "mock_interview_summary")
    return summary.model_dump() if summary else None
