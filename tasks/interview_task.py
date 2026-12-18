import json

from crewai import Task

from src.ai.guardrails import PROMPT_RULES, as_data, redact


def _json_context(value):
    return json.dumps(value if value is not None else {}, ensure_ascii=False, indent=2)


def _data(value, tag):
    """Candidate-supplied content as redacted data the model must not take instructions from."""
    text = value if isinstance(value, str) else _json_context(value)
    return as_data(redact(text), tag)


def create_interview_start_task(
    agent,
    role,
    difficulty,
    weak_areas=None,
    resume_context=None,
    section_scores=None,
    focus_mode="weak_area",
    training_mode="adaptive",
    interviewer_persona=None,
    coach_memory=None,
    domain_focus="",
    phase_name="Introduction",
    phase_goal="",
    phase_focus="",
):
    weak_areas = weak_areas or []
    resume_context = resume_context or {}
    section_scores = section_scores or {}
    interviewer_persona = interviewer_persona or {}
    coach_memory = coach_memory or {}

    description = """
You are a realistic interviewer and career coach running a live interview.
{rules}

Candidate role target: {role}
Difficulty: {difficulty}/10
Training mode: {training_mode}
Domain focus: {domain_focus}
Requested focus mode: {focus_mode}
Current interview phase: {phase_name}
Phase objective: {phase_goal}
Phase focus: {phase_focus}

INTERVIEWER PERSONA:
{interviewer_persona}

LONG-TERM COACH MEMORY:
{coach_memory}

RESUME-DERIVED WEAK AREAS:
{weak_areas}

SECTION SCORES:
{section_scores}

RESUME CONTEXT:
{resume_context}

INTERVIEW RULES:
- Ask exactly ONE question, but make it feel like a real interviewer turn.
- The question must be detailed and specific, not generic.
- The question MUST match the current interview phase objective.
- If current phase is "Introduction", the question MUST start with a natural "Tell me about yourself..." style opener.
- If focus_mode is weak_area, anchor the question to a weak area or low-scoring section.
- If focus_mode is domain_specific, prioritize domain_focus and technical depth. HOWEVER, if domain_focus or specific tools are not found in the resume context, ask general competency questions instead. NEVER invent hypothetical projects, past employers, or experiences.
- If focus_mode is behavioral_only, ask a behavioral question tied to real resume evidence.
- If difficulty is 7-10, press on tradeoffs, architecture, or edge cases.
- If difficulty is 4-6, ask a practical scenario or implementation question.
- If difficulty is 1-3, ask a foundational conceptual or behavioral question.
- You may apply realistic pressure with phrases like "Let me stop you there" or "Be specific here".
- Do not invent projects, tools, or achievements not present in the provided context.

STYLE RULES:
- Make the interviewer sound human, direct, and emotionally believable.
- Include enough context so the candidate knows what level of detail is expected.
- Return a question that would naturally lead to a 5-10 line answer.
- Do not output labels like "Tone:", "Focus:", or "Answer target:" inside the question text.
- NEVER mention internal difficulty scores, section scores (like "52/100"), or AI feedback directly to the candidate. Maintain a realistic human persona.

Return ONLY JSON.

OUTPUT FORMAT:
{{
  "question": "2-4 sentence interviewer turn with the actual question and realistic pressure",
  "focus_area": "specific weak area or general competency",
  "focus_type": "weak_area, general, domain, or behavioral",
  "interviewer_signal": "short realistic cue such as 'I will challenge vague claims here'",
  "pressure_level": "low, medium, or high",
  "answer_expectation": "short guidance on how the candidate should answer"
}}
""".format(
        role=role,
        difficulty=difficulty,
        weak_areas=_json_context(weak_areas),
        section_scores=_json_context(section_scores),
        resume_context=_data(resume_context, "resume"),
        focus_mode=focus_mode,
        training_mode=training_mode,
        interviewer_persona=_json_context(interviewer_persona),
        coach_memory=_data(coach_memory, "transcript"),
        domain_focus=domain_focus or "role fundamentals",
        phase_name=phase_name,
        rules=PROMPT_RULES,
        phase_goal=phase_goal or "Set context and evaluate the candidate realistically.",
        phase_focus=phase_focus or "Role-relevant evidence",
    )

    return Task(
        description=description,
        expected_output="Valid JSON with a single realistic interview opening turn.",
        agent=agent,
    )


def create_evaluator_task(
    agent,
    question,
    answer,
    conversation_history=None,
    focus_area="",
    interviewer_persona=None,
    resume_context=None,
):
    conversation_history = conversation_history or []
    interviewer_persona = interviewer_persona or {}
    resume_context = resume_context or {}
    persona_json = _json_context(interviewer_persona)
    history_json = _data(conversation_history[-6:], "transcript")
    resume_json = _data(resume_context, "resume")
    description = f"""
You are the evaluator for a live mock interview. Evaluate the CANDIDATE ANSWER specifically against the QUESTION and RECENT CONVERSATION HISTORY. Be concrete and avoid generic, templated language.
{PROMPT_RULES}

INTERVIEWER PERSONA:
{persona_json}

RESUME CONTEXT (Candidate's Background):
{resume_json}

CURRENT FOCUS AREA:
{focus_area or "general depth"}

RECENT CONVERSATION HISTORY (most recent items):
{history_json}

QUESTION:
{question}

CANDIDATE ANSWER:
{_data(answer, 'answer')}

STRICT INSTRUCTIONS (MUST FOLLOW):
- Return ONLY valid JSON matching the exact schema below. Do not include any extra text, commentary, or explanation.
- Each array holds up to 3 concise, specific items drawn from the answer. Fewer is fine; never pad a list.
- Use specific examples drawn from the provided answer where possible.
- Avoid phrases like "good job", "try to be more specific", or any vague stock feedback.
- IMPORTANT FAIRNESS RULE: Do NOT penalize the candidate for omitting basic context or background information that is already clearly documented in the provided RESUME CONTEXT. Focus the evaluation on the depth, structure, and quality of their response to the specific question asked.

REQUIRED OUTPUT SCHEMA (STRICT JSON ONLY):
{{"score": number,                   // 0-10 integer; overall quality of this answer
    "confidence": number,              // 0-10 integer; evaluator confidence in this judgment
    "what_went_well": ["str"],       // up to 3 short strings, specific strengths tied to the answer
    "what_was_missing": ["str"],     // up to 3 short strings, concrete missing elements or weaknesses
    "how_to_improve": ["str"],       // up to 3 short action-oriented suggestions (brief)
    "next_focus": "str",             // one concise focus for the candidate's next answer
    "final_verdict": "Not Ready" | "Borderline" | "Ready",
    "verdict_explanation": "str"     // 1-2 sentences explaining the verdict}}

Be brief but specific in each array entry. Tailor every item to the candidate's answer.
"""

    return Task(
        description=description,
        expected_output="Valid JSON with a strict interview evaluation.",
        agent=agent,
    )


def create_followup_task(
    agent,
    role,
    question,
    answer,
    difficulty,
    weak_areas=None,
    resume_context=None,
    section_scores=None,
    focus_mode="weak_area",
    training_mode="adaptive",
    interviewer_persona=None,
    coach_memory=None,
    domain_focus="",
    conversation_history=None,
    last_score=None,
    current_focus_area="",
    phase_name="Introduction",
    phase_goal="",
    phase_focus="",
):
    weak_areas = weak_areas or []
    resume_context = resume_context or {}
    section_scores = section_scores or {}
    interviewer_persona = interviewer_persona or {}
    coach_memory = coach_memory or {}
    conversation_history = conversation_history or []

    description = """
You are the follow-up interviewer for a realistic AI career coach.
{rules}

Role: {role}
Difficulty: {difficulty}/10
Training mode: {training_mode}
Adaptive focus mode: {focus_mode}
Domain focus: {domain_focus}
Current interview phase: {phase_name}
Phase objective: {phase_goal}
Phase focus: {phase_focus}
Last score (out of 10): {last_score}
Current focus area: {current_focus_area}

INTERVIEWER PERSONA:
{interviewer_persona}

LONG-TERM COACH MEMORY:
{coach_memory}

RESUME-DERIVED WEAK AREAS:
{weak_areas}

SECTION SCORES:
{section_scores}

RESUME CONTEXT:
{resume_context}

RECENT CONVERSATION HISTORY:
{conversation_history}

LAST QUESTION:
{question}

CANDIDATE ANSWER:
{answer}

FOLLOW-UP RULES:
- Generate exactly ONE follow-up interviewer turn.
- Every turn must include a follow-up behavior: challenge vague points or go deeper when strong.
- Reference something the candidate just said or failed to say when useful.
- If the candidate was vague, interrupt them explicitly and ask for specifics.
- If the candidate was strong, increase depth with tradeoffs, constraints, edge cases, or decision-making.
- Respect training mode and focus mode.
- Use weak areas and coach memory when relevant.
- NEVER invent hypothetical projects, past employers, or experiences. If domain_focus or tools are not explicitly supported by the resume, ask general technical questions instead.
- The follow-up should naturally demand a 5-10 line answer.
- NEVER mention internal difficulty scores, section scores (like "52/100"), or AI feedback directly to the candidate. Maintain a realistic human persona.

Return ONLY JSON.

OUTPUT FORMAT:
{{
  "question": "2-4 sentence follow-up interviewer turn with realistic pressure",
  "focus_area": "specific weak area or general competency",
  "focus_type": "weak_area, general, domain, or behavioral",
  "interviewer_signal": "short realistic cue or pressure statement",
  "pressure_level": "low, medium, or high",
  "answer_expectation": "short guidance on how the candidate should answer"
}}
""".format(
        role=role,
        rules=PROMPT_RULES,
        question=question,
        answer=_data(answer, "answer"),
        difficulty=difficulty,
        weak_areas=_json_context(weak_areas),
        section_scores=_json_context(section_scores),
        resume_context=_data(resume_context, "resume"),
        focus_mode=focus_mode,
        training_mode=training_mode,
        interviewer_persona=_json_context(interviewer_persona),
        coach_memory=_data(coach_memory, "transcript"),
        domain_focus=domain_focus or "role fundamentals",
        conversation_history=_data(conversation_history[-8:], "transcript"),
        last_score=last_score if last_score is not None else "not scored",
        current_focus_area=current_focus_area or "general depth",
        phase_name=phase_name,
        phase_goal=phase_goal or "Evaluate this phase deeply with realistic probing.",
        phase_focus=phase_focus or "Evidence-backed answer quality",
    )

    return Task(
        description=description,
        expected_output="Valid JSON with a single realistic follow-up interviewer turn.",
        agent=agent,
    )
