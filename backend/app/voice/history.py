"""Keep a bounded, per-call snapshot of dialogue for the text model."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING

from pipecat.processors.aggregators.llm_context import LLMContext

from app.voice.interview import AUTOMATION_QUESTION, RECRUITMENT_PROCESS_QUESTION, analyze_candidate_turn, interview_fact_question, normalized
from app.voice.interview_reply import CLAUSE_BOUNDARY, RecruitmentScope, candidate_question, split_recruitment_request, verified_process_reply
from app.voice.opening_guard import IDENTITY_REQUEST, opening_guard_intent
from app.voice.performance import VoiceTurn
from app.voice.question_intent import clarification_reply
from app.voice.recognition import requested_language

if TYPE_CHECKING:
    from app.voice.session import Conversation

MAX_HISTORY_MESSAGES = 80
MAX_HISTORY_CHARACTERS = 32000
HISTORY_PREFIX = "Earlier conversation in chronological order (JSON evidence):\n"
LATEST_REQUEST = "\n\nLatest caller utterance:\n"
PENDING_CLARIFICATION = "\nPending clarification for the latest request (JSON evidence):\n"
INTERVIEW_CORRECTION = re.compile(r"^(?:actually[,:]?\s+(?:i|we)\s+personally\b|(?:i misspoke|let me correct that)\b)", re.I)
ASSERTED_PLAN = re.compile(r"^(?:i|we)(?:['’](?:m|re)| (?:am|are))?\s+(?:need|have|require|want|plan(?:ning)?|start(?:ing)?)\b", re.I)
EXPLICIT_CORRECTION = re.compile(r"^(?:correction\s*[:,-]|i meant\s|திருத்தம்\s*[:,-])", re.I)
CHANGE = re.compile(r"(?:^|[,;]\s*|\band\s+)(?:please\s+)?(add|include|remove|drop|replace)\b", re.I)
CHANGE_ACTIONS = {"add": "add", "include": "add", "remove": "remove", "drop": "remove", "replace": "replace"}
TENTATIVE = re.compile(r"\b(?:maybe|perhaps|possibly)\b", re.I)
TOPIC_FRAGMENT = re.compile(r"(?:[A-Z][A-Z0-9-]{1,23}|[A-Z][a-zA-Z0-9-]{1,23}(?:\s+[A-Z][a-zA-Z0-9-]{1,23}){1,3})")
TRAILING_INCOMPLETE_TOPIC = re.compile(r"(?<!\w)([A-Z][a-zA-Z0-9-]{1,23}(?:[ \t]+[A-Z][a-zA-Z0-9-]{1,23}){0,3})(?:\.{2,}|…|—)$")
RECAP_QUESTION = re.compile(
    r"\b(?:what did (?:i|we) (?:say|mention|tell you)|did (?:i|we) (?:confirm|agree|decide))\b|"
    r"பற்றி\s+என்ன\s+(?:சொன்னேன்|கூறினேன்)", re.I,
)


def latest_caller_message(context: LLMContext) -> dict | None:
    return next((message for message in reversed(context.get_messages())
                 if isinstance(message, dict) and message.get("role") == "user"), None)


def caller_text_from_parts(parts: list[str]) -> str:
    text = "".join(parts)
    if text.startswith(HISTORY_PREFIX):
        _, boundary, latest = text.partition(LATEST_REQUEST)
        if boundary:
            return latest
    return text


def caller_evidence(text: str, *, superseded: bool, follows_question: bool) -> dict:
    entry = {"speaker": "caller", "text": text}
    statement = text.strip()
    if EXPLICIT_CORRECTION.match(statement) or INTERVIEW_CORRECTION.match(statement):
        entry["evidence"] = "explicit_correction"
    elif CHANGE.match(statement):
        entry.update(evidence="explicit_list_change",
                     operations=[CHANGE_ACTIONS[verb.lower()] for verb in CHANGE.findall(statement)])
    elif statement.endswith("?"):
        entry.update(evidence="question", request_status="superseded" if superseded else "earlier")
    elif TENTATIVE.search(statement):
        entry["evidence"] = "mixed_certainty" if ASSERTED_PLAN.match(statement) else "tentative_statement"
    elif ASSERTED_PLAN.match(statement):
        entry["evidence"] = "caller_assertion"
    elif cutoff := TRAILING_INCOMPLETE_TOPIC.search(statement):
        entry.update(evidence="incomplete_utterance", topics=[cutoff[1]])
    else:
        fragments = [part.strip() for part in statement.split(".") if part.strip()]
        if not follows_question and 0 < len(fragments) <= 4 and all(TOPIC_FRAGMENT.fullmatch(part) for part in fragments):
            entry.update(evidence="unresolved_mentions", topics=fragments)
        else:
            entry["evidence"] = "caller_utterance"
    if superseded and entry["evidence"] != "question":
        entry["reply_status"] = "interrupted_or_superseded"
    return entry


def pending_clarifications(entries: list[dict], latest: str) -> list[dict[str, str]]:
    if not RECAP_QUESTION.search(latest):
        return []
    pending = []
    seen = set()
    newer_caller_text = []
    for entry in entries:
        for topic in entry.get("topics", []):
            target = re.compile(rf"(?<!\w){re.escape(topic)}(?!\w)", re.I)
            key = topic.casefold()
            if key in seen or not target.search(latest) or any(target.search(text) for text in newer_caller_text):
                continue
            reason = "incomplete_utterance" if entry["evidence"] == "incomplete_utterance" else "mention_only"
            pending.append({"topic": topic, "reason": reason})
            seen.add(key)
            if len(pending) == 3:
                return pending
        if entry["evidence"] in {"caller_assertion", "explicit_correction", "explicit_list_change"}:
            newer_caller_text.append(entry["text"])
    return pending


def snapshot_for_model(
    context: LLMContext, *, current_message: dict | None = None, turns: Iterable[VoiceTurn] = (),
    structured_history: bool = False, latest_override: str | None = None,
) -> LLMContext:
    source = context.get_messages()
    boundary = len(source)
    if current_message is not None:
        boundary = next(index + 1 for index, message in enumerate(source) if message is current_message)
    by_message = {turn.user_message_id: turn for turn in turns}
    messages = []
    retained = []
    caller_history = []
    structured_history = structured_history and current_message is not None and isinstance(current_message.get("content"), str)
    framing = len(HISTORY_PREFIX) + len(LATEST_REQUEST) + 2 if structured_history else 0
    remaining = MAX_HISTORY_CHARACTERS - framing
    for index in range(boundary - 1, -1, -1):
        message = source[index]
        if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        if message is current_message and latest_override is not None:
            content = latest_override
        turn = by_message.get(id(message))
        superseded = turn is not None and turn.superseded_by is not None
        separator_length = 0
        entry = None
        if structured_history and message is not current_message:
            if message["role"] == "user":
                preceding = source[index - 1] if index else None
                follows_question = isinstance(preceding, dict) and preceding.get("role") == "assistant" and (
                    str(preceding.get("content", "")).rstrip().endswith("?")
                )
                entry = caller_evidence(content, superseded=superseded, follows_question=follows_question)
            else:
                entry = {"speaker": "assistant", "playback": "confirmed", "text": content}
            content = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
            separator_length = 1
        elif message is not current_message and superseded:
            content = "Earlier caller speech for reference only. " + json.dumps({
                "turn": turn.id, "request_status": "superseded", "response_status": turn.reason or turn.outcome,
                "caller_speech": content,
            }, ensure_ascii=False)
        if len(content) + separator_length > remaining:
            if messages:
                break
            content = content[-remaining:]
        messages.append({"role": message["role"], "content": content})
        retained.append(message)
        if entry and entry["speaker"] == "caller":
            caller_history.append(entry)
        remaining -= len(content) + separator_length
        if len(messages) >= MAX_HISTORY_MESSAGES or remaining <= 0:
            break
    messages.reverse()
    if messages and messages[0]["role"] == "assistant":
        messages.pop(0)
        retained.pop()
    context.set_messages([*reversed(retained), *source[boundary:]])
    if structured_history:
        evidence = HISTORY_PREFIX + "[" + ",".join(message["content"] for message in messages[:-1]) + "]"
        latest = messages[-1]["content"]
        if pending := pending_clarifications(caller_history, latest):
            note = PENDING_CLARIFICATION + json.dumps(pending, ensure_ascii=False)
            if len(evidence) + len(note) + len(LATEST_REQUEST) + len(latest) <= MAX_HISTORY_CHARACTERS:
                evidence += note
        # Pipecat's Gemini adapter expects a plain text part for a regular turn.
        messages = [{"role": "user", "content": evidence + LATEST_REQUEST + latest}]
    return LLMContext(messages)


def prepare_caller_turn(
    call: Conversation, context: LLMContext, current_message: dict, *, opening_context: bool = False,
    transcript_segments: tuple[int, ...] = (),
) -> LLMContext:
    if interview := call.interview:
        started = time.perf_counter_ns()
        elapsed = interview.elapsed(time.monotonic(), call.started_monotonic)
        text = current_message.get("content")
        pending_question = False
        pending_correction = False
        scope: RecruitmentScope = "interview"
        technical_request = None
        unresolved_request = None
        acknowledge_completed_answer = False
        statements: list[str] = []
        turn = call.performance.active
        if isinstance(text, str):
            scope, technical_request = split_recruitment_request(text)
            references = transcript_segments if call.can_retain_transcript else ()
            low_confidence = any(call.transcript[index - 1].get("recognition_needs_review", False) for index in references)
            question = interview.outstanding_question
            question_text = question.text if question else ""
            analysis = analyze_candidate_turn(text, low_confidence=low_confidence, pending_question=question_text)
            statements = list(analysis.statements)
            substantive = bool(statements)
            repairing = bool(analysis.repeat_requested or analysis.question_clarification or analysis.connection_check
                             or analysis.clarification or analysis.operation in {"wait", "ask_permission"})
            acknowledge_completed_answer = bool(substantive and not (repairing or analysis.needs_review
                or analysis.skip_requested or analysis.operation or analysis.questions or scope != "interview"))
            if references and substantive:
                interview.committed_answers[references[0]] = analysis, references, question.id if question else None
            pending_correction = any(EXPLICIT_CORRECTION.match(part) or INTERVIEW_CORRECTION.match(part) for part in statements)
            if substantive:
                interview.observe_answer(text, analysis)
            # A mixed answer can supply evidence while the caller is still asking for repair.
            if analysis.skip_requested or (substantive and not repairing and not analysis.needs_review):
                interview.outstanding_question = None
            pending_question = bool(analysis.questions or repairing or scope != "interview")
            if turn:
                turn.automation_question = bool(AUTOMATION_QUESTION.fullmatch(normalized(text)))
                turn.guard_repeated_opening = not (IDENTITY_REQUEST.search(text) or turn.automation_question)
                turn.keep_opening_greeting = opening_guard_intent(text) == "greeting"
                turn.discussing_recruitment = bool(RECRUITMENT_PROCESS_QUESTION.search(text))
                turn.recruitment_scope = scope
                turn.recruitment_process_reply = verified_process_reply(text)
                turn.asked_to_repeat = analysis.repeat_requested
                turn.hold_interviewer_question = interview.outstanding_question is not None
                reply_parts = []
                if question and not analysis.skip_requested:
                    if analysis.connection_check:
                        reply_parts.append("I'm here.")
                    if analysis.question_clarification:
                        reply_parts.append(clarification_reply(normalized(analysis.question_clarification), normalized(question_text)))
                    if analysis.repeat_requested or (analysis.connection_check and not analysis.question_clarification):
                        turn.replay_question = question
                questions = analysis.questions
                if turn.user_message_id is not None and questions:
                    interview.remember_candidate_questions(questions)
                only_repeat = analysis.repeat_requested and not (
                    statements or analysis.questions or analysis.question_clarification or analysis.connection_check or analysis.skip_requested
                )
                routed = {identifier: pending for identifier, pending in interview.pending_questions.items()
                          if any(normalized(pending) == normalized(current) for current in questions)}
                if not routed and not only_repeat and (pending_correction or (analysis.connection_check and not question and not substantive)):
                    routed = dict(interview.pending_questions)
                if substantive and not repairing and not pending_correction:
                    for identifier in interview.pending_questions.keys() - routed.keys():
                        interview.pending_questions.pop(identifier)
                if routed:
                    turn.input_intent = "connection_check" if analysis.connection_check else "candidate_question"
                    turn.acknowledge_connection = analysis.connection_check and not reply_parts
                    addressed: dict[int, str] = {}
                    for identifier, candidate_question in routed.items():
                        requested, _ = split_recruitment_request(candidate_question)
                        if fact := interview_fact_question(candidate_question):
                            addressed[identifier] = interview.opening_answer(fact, elapsed=elapsed)
                        elif requested == "process":
                            addressed[identifier] = verified_process_reply(candidate_question)
                        elif requested == "stage":
                            addressed[identifier] = "This call is a screening interview."
                    if addressed:
                        turn.candidate_question_ids = tuple(addressed)
                        turn.application_reply = " ".join(dict.fromkeys(addressed.values()))
                    else:
                        identifier, routed_text = next(iter(routed.items()))
                        turn.candidate_question_ids = (identifier,)
                        scope, technical_request = split_recruitment_request(routed_text)
                        turn.recruitment_scope = scope
                        turn.discussing_recruitment |= scope != "interview"
                        turn.recruitment_process_reply = verified_process_reply(routed_text)
                        if statements and normalized(routed_text) not in normalized(text):
                            unresolved_request = technical_request or routed_text
                            technical_request = None
                        else:
                            technical_request = technical_request or routed_text
                        turn.technical_question = True
                elif analysis.skip_requested:
                    turn.input_intent = "skip"
                    if not statements:
                        technical_request = "The candidate explicitly skipped the outstanding interview question. Move to a different topic."
                elif analysis.repeat_requested:
                    turn.input_intent = "repeat"
                    if not question:
                        reply_parts.append("I haven't asked the next question yet.")
                elif analysis.question_clarification:
                    turn.input_intent = "question_clarification"
                elif analysis.connection_check:
                    turn.input_intent = "connection_check"
                    if not question:
                        reply_parts.append("I'm here. Please go ahead.")
                elif analysis.operation and (not substantive or analysis.operation == "wait"):
                    turn.input_intent = analysis.operation
                    turn.application_reply = {
                        "wait": "Take your time.",
                        "ask_permission": "Of course. What would you like to ask?",
                        "answer_finished": "Thanks. Could you briefly confirm the main point of your answer?",
                    }[analysis.operation]
                elif fact := interview_fact_question(text):
                    turn.application_reply = interview.opening_answer(fact, elapsed=elapsed)
                    turn.input_intent = "candidate_question"
                elif analysis.clarification:
                    turn.input_intent = "technical_clarification"
                    turn.application_reply = analysis.clarification
                else:
                    turn.input_intent = "answer" if statements else "acknowledgment"
                if reply_parts:
                    if turn.technical_question:
                        turn.question_followup = " ".join(reply_parts)
                    else:
                        turn.application_reply = " ".join((*reply_parts, turn.application_reply or "")).strip()
                if turn.hold_interviewer_question and not (turn.application_reply or turn.replay_question or turn.technical_question):
                    turn.application_reply = ("I caught part of your answer. Could you briefly repeat the main point?"
                                              if substantive else "I'm listening. Please go ahead.")
                turn.mark("intent_classified")
        diagnostics = call.diagnostics
        if turn and turn.replay_question and not turn.technical_question:
            # A requested playback does not need a Gemini prompt or a planner snapshot.
            return context
        pending_question = pending_question or bool(interview.pending_questions)
        evidence = interview.context(elapsed,
                                     question_pending=pending_question, correction_pending=pending_correction, reply_scope=scope,
                                     latest_statements=statements, unresolved_request=unresolved_request,
                                     acknowledge_completed_answer=acknowledge_completed_answer)
        diagnostics["sana_planner_processing_ns"] = diagnostics.get("sana_planner_processing_ns", 0) + time.perf_counter_ns() - started
        snapshot = snapshot_for_model(context, current_message=current_message, turns=call.performance.turns.values(),
                                      structured_history=True, latest_override=technical_request)
        message = snapshot.get_messages()[0]
        return LLMContext([{"role": "user", "content": "Interview reference data (JSON):\n" + evidence + "\n\n" + message["content"]}])
    if opening_context and isinstance(text := current_message.get("content"), str):
        if language := requested_language(text):
            call.preferred_language = language
        if turn := call.performance.active:
            intent = opening_guard_intent(text)
            turn.guard_repeated_opening = intent is not None
            turn.keep_opening_greeting = intent == "greeting"
    return snapshot_for_model(context, current_message=current_message, turns=call.performance.turns.values(),
                              structured_history=opening_context)


def remember_playback(context: LLMContext, user_message_id: int | None, text: str) -> None:
    if user_message_id is None or not text:
        return
    messages = context.get_messages()
    for index in range(len(messages) - 1, -1, -1):
        if id(messages[index]) == user_message_id:
            messages.insert(index + 1, {"role": "assistant", "content": text})
            return
