from crewai import Task

from src.ai.guardrails import PROMPT_RULES, as_data, redact


def create_resume_analysis_task(agent, resume_content, target_role=""):
    role_ctx = f"Target Role: {target_role}\n" if target_role else "Target Role: General Software Engineering\n"
    description = f"""
You are Jobify Resume Lab: a Senior Technical Recruiter and ATS Specialist.
Analyze the resume deeply and return ONLY strict JSON. Provide practical, real-world insights that actually attract recruiters.
{PROMPT_RULES}

---------------------
{role_ctx}
RESUME (contact details and personal characteristics removed):
{as_data(redact(resume_content), 'resume')}
---------------------

CRITICAL RULES:
- Every issue MUST map to exact real text copied from the resume in the "original" field.
- If the resume does not prove a metric, tool, result, employer, leadership scope, or achievement, DO NOT add it.
- Use action_type "replace" only for safe wording edits that preserve the exact claim.
- Use action_type "manual" when the candidate must add missing evidence themselves. In that case, "improved" must be guidance, not a fake replacement.
- The "improved" field must either be a truthful replacement OR a manual instruction that says what verified detail is needed.
- Focus strictly on business impact, ATS keyword optimization, and recruiter readability (6-second scan).
- Do not provide generic language tweaks. Only suggest changes that make the candidate look more competent or hireable.
- Do not invent fake employers, metrics, tools, or achievements.
- If a metric is missing, ask for a verified metric or honest scope detail. Never invent the number or outcome.
- Prefer high-value issues from the summary, recent experience, and key skills.
- Return at most 6-8 total issues.
- The summary feedback must sound like a real hiring manager's debrief notes.
- Each issue should include insight, guidance, and evidence_needed.

Return ONLY JSON. Do not include any extra text.

OUTPUT FORMAT (STRICT JSON ONLY):
{{
  "score": number,                       // 0-100 integer; calculated overall resume score
  "breakdown": {{
    "impact": number,                    // 0-100 integer; score for impact
    "clarity": number,                   // 0-100 integer; score for clarity
    "structure": number,                 // 0-100 integer; score for structure
    "ats": number                        // 0-100 integer; score for ATS readiness
  }},
  "sections": [
    {{
      "section": "experience",
      "issues": [
        {{
          "original": "Worked on a chatbot to help customers",
          "problem": "The line names the project but does not prove scope, ownership, tools, or outcome.",
          "improved": "Manual edit needed: keep the chatbot claim, then add only verified details such as your role, stack, users, evaluation result, or what changed after launch.",
          "action_type": "manual",
          "severity": "high",
          "category": "impact",
          "insight": "Recruiters can see the task, but not the weight of the work.",
          "guidance": "Do not add ticket reduction or resolution-time claims unless they actually happened and you can defend them.",
          "evidence_needed": ["your exact responsibility", "tools actually used", "verified scope", "real outcome if available"]
        }}
      ]
    }}
  ],
  "summary_feedback": {{
    "strengths": ["Strong technical foundation", "Good progression of titles"],
    "weaknesses": ["Impact is buried under passive language", "Missing critical ATS keywords for senior roles"],
    "priority_fixes": ["Quantify the scale of your last two projects", "Move tech stack keywords higher up"]
  }}
}}
"""

    return Task(
        description=description,
        expected_output="Valid JSON matching Jobify Resume Lab schema with grounded issues and replacements.",
        agent=agent
    )
