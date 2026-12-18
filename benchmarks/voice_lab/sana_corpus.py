"""Fictional applicants and offline reply banks for the ten-minute Sana audit."""

GATES = (
    ("identity", "Yes, speaking."),
    ("availability", "Yes, I can talk."),
    ("recording", "Yes, you can record."),
)
PARTICIPATION_CLARIFICATION = {"label": "availability-clarification", "gate": "availability", "text": "Yes."}

# Each applicant has an independent reference record. Reply text is caller speech.
PROFILES = (
    {
        "id": "sana-ai-ml", "network": "normal", "candidate_name": "Arjun Rao", "role": "AI/ML Engineer",
        "experience_years": 3,
        "jd": "Build Python retrieval applications using LangChain and LangGraph. Select and evaluate a vector store, "
              "integrate an LLM with source citations, serve through FastAPI, and deploy and monitor on AWS. "
              "Own retrieval evaluation, regression checks, and production reliability.",
        "resume": "Arjun Rao. Three years of Python and applied machine learning. At fictional Banyan Labs, built a "
                  "policy chatbot using LangChain, FAISS, a hosted LLM and FastAPI. Used LangGraph for a retrieval "
                  "routing prototype. Helped deploy a pilot to AWS. Wrote a small retrieval evaluation set. No claim "
                  "of load-testing or owning AWS production infrastructure.",
        "priority": ["Python service design", "RAG and vector retrieval", "LangChain and LangGraph", "LLM grounding",
                     "FastAPI deployment on AWS", "Evaluation and monitoring"],
        "facts": ["Three years of experience", "FAISS supported the pilot", "Public cloud deployment was a pilot",
                  "Corrected evaluation set size from 80 to 60", "No production ownership or concurrency measurements"],
        "long": [
            "I worked on a policy chatbot for our internal support team. We had a set of product manuals and monthly updates. My part was the Python ingestion job and the retrieval endpoint. I started with larger chunks, but the top passages often mixed two policy sections.",
            "I switched to smaller sections with an overlap and retained the heading and document version. We kept a small set of questions that staff had written. I compared what came back before asking the model to answer, so I could distinguish a retrieval miss from a poor answer.",
            "My teammate set up the AWS service. I wrote the health endpoint and checked the application logs. I can explain the retrieval work in depth. I have less experience operating the cloud service.",
        ],
        "replies": [
            ("faiss|vector|index|embedding", "For our document count, FAISS gave us a quick local baseline. I chose it for the pilot. I'd compare update costs and memory with a hosted vector store before using it at a larger scale."),
            ("langgraph|routing|state|graph", "I built a LangGraph prototype that routed low-confidence retrieval back through a reformulated query. The graph had a step limit. It was a prototype, and we kept the simpler chain in the pilot."),
            ("langchain|rag|retriev|chunk", "LangChain let me swap the chunker and retriever. I stored the original section ID and page as metadata so that I could debug citations and compare retrieved passages."),
            ("llm|citation|ground|hallucinat|model", "If we didn't retrieve a relevant source, we said that we couldn't support an answer. I tested a few questions about outdated policies. An unsupported answer should never count as correct."),
            ("aws|cloud|deploy|production|pilot", "We deployed a FastAPI pilot to AWS. A teammate handled infrastructure and permissions. I added the health check and logged response times. I didn't own the rollout to production."),
            ("latency|scal|concurr|load|traffic", "I haven't measured concurrent production requests. I'd run a staged load test and track queueing and tail latency. In the pilot I only measured single-request latency."),
            ("fastapi|endpoint|python|api|service", "FastAPI validated the request and handed retrieval to a separate Python function. I set a deadline for the downstream model call and returned an error with a trace ID when it timed out."),
            ("evaluation|metric|test|accuracy|benchmark", "I started with about eighty evaluation questions. I compared passage recall and citation correctness, then separated errors caused by stale documents. We reviewed a sample with two support staff."),
            ("monitor|log|alert|reliab", "I separated retrieval failures, model timeouts and HTTP errors in our logs. I would add alerts for bad tail latency and a jump in unsupported answers."),
            ("security|privacy|permission|access", "The documents were internal. We filtered on document access before building the prompt. I didn't implement the identity provider, so I can't explain how it issued tokens."),
            ("trade.off|lesson|challenge|improv|decision", "I spent too long tuning answer wording before checking the search results. I'd start with a retrieval baseline and save changes to chunking as measurable experiments."),
            ("team|contribut|own|role|responsib", "I owned the Python ingestion and API code. My colleague managed the deployment. We reviewed the evaluation together, and the support team supplied the test questions."),
        ],
        "correction": "One correction about my evaluation work. I said eighty questions earlier. It was sixty in the final reviewed set.",
        "correction_after": "topic-8",
        "candidate_question": "What does the role description say about ownership of production monitoring?",
    },
    {
        "id": "sana-full-stack", "network": "normal", "candidate_name": "Meera Iyer", "role": "Full Stack Developer",
        "experience_years": 4,
        "jd": "Build accessible React and TypeScript interfaces, Node.js REST APIs, and PostgreSQL data models. "
              "Improve automated testing, Git review, Docker deployments and observability. Own practical delivery "
              "and investigate failures across the frontend and backend.",
        "resume": "Meera Iyer. Four years of full-stack development at fictional Tamarind Studio. Built a warehouse "
                  "returns portal with React, TypeScript, Node.js, REST, and PostgreSQL. Shipped Docker images through "
                  "CI and supported staging and production releases. Led frontend accessibility improvements and "
                  "wrote integration tests. Kubernetes was handled by a platform team.",
        "priority": ["React and TypeScript interface design", "Accessible frontend", "Node.js and REST",
                     "PostgreSQL", "Testing and Git delivery", "Docker deployment and observability"],
        "facts": ["Four years of experience", "Personally wrote integration tests, colleague wrote unit tests",
                  "Corrected ownership of Docker rollback to assisting the platform engineer"],
        "long": [
            "My recent project was a warehouse returns portal. Before the portal, staff kept returns in a shared spreadsheet and sometimes changed the same row. I built the React search screen, the return form, and part of the Node service. The frontend used typed response objects and showed recoverable errors next to their fields.",
            "For the service, we used PostgreSQL transactions to keep return lines and stock updates consistent. A duplicate request could arrive when a slow network caused a retry, so we stored a request key with the result and returned the original outcome. I wrote integration tests around that flow.",
            "I built the Docker image and checked the staging deployment. On release day I paired with a platform engineer for production. I also tested the form with keyboard navigation and a screen reader.",
        ],
        "replies": [
            ("react|component|frontend|interface|ui", "I kept form state in a reducer and server state separate. That made retries predictable. I lifted shared filters into the URL so two staff members could share a search."),
            ("typescript|type", "I defined the expected response type and validated the API response at runtime. The browser can still receive an older API response during a rolling release."),
            ("accessib|keyboard|screen reader|focus", "I checked focus after validation, labels on inputs and visible error text. We tried the form with keyboard navigation and announced success through a live region."),
            ("postgres|sql|schema|database|transaction|query", "The returns table had a unique request key and a foreign key to the order. We wrote the stock adjustment and the return in one transaction."),
            ("node|api|rest|endpoint|http|retry|duplicate", "The REST endpoint validates the payload in Node, then writes within a transaction. A repeated idempotency key returns the existing outcome, even if the first response was lost."),
            ("test|regression|integration|unit", "I wrote the integration tests for retries and stock updates against a test database. My colleague wrote the unit tests. We also ran a browser smoke test before release."),
            ("git|review|branch|merge|ci", "We used small feature branches and peer review. Lint and test checks ran in CI. I kept the database change in a separate commit so it was easier to review."),
            ("docker|container|image|deploy|rollback|production|staging", "I built the Docker image and deployed it to staging. I was involved with a production rollback once. That experience taught me to check whether schema changes could be rolled back safely."),
            ("observab|monitor|log|latency|failure", "I added request IDs and error logs, then separated validation errors from failures in the database. Longer-term alerting was owned by the platform team."),
            ("security|auth|permission", "Warehouse staff could see only their own site. The service checked the permission on every request. We didn't rely on which rows the React app hid."),
            ("concurr|scal|performance|traffic", "Our biggest issue was simultaneous updates to a return. We used database constraints and measured p95 latency in staging. I haven't tested beyond our warehouse workload."),
            ("trade.off|lesson|challenge|improv|decision", "I would make the production cutover smaller and log retry counts earlier. We fixed most of the confusing error messages only after staff used the first release."),
        ],
        "correction": "To clarify my rollback experience, I helped diagnose and verify the rollback. The platform engineer executed it. I owned the staging deployment.",
        "correction_after": "topic-8",
        "candidate_question": "How much of the advertised role is focused on React accessibility work?",
    },
    {
        "id": "sana-backend", "network": "jitter", "candidate_name": "Nikhil Menon", "role": "Backend Developer",
        "experience_years": 2,
        "jd": "Develop Python and FastAPI REST services backed by PostgreSQL and Redis. Implement token-based "
              "authentication, write automated tests, package with Docker and support releases. Improve concurrency "
              "and diagnose operational failures.",
        "resume": "Nikhil Menon. Two years of Python backend development at fictional Cedar Desk. Built a ticketing "
                  "API in FastAPI using PostgreSQL, Redis, authentication middleware and Docker. Wrote several "
                  "unit tests and helped with staging deployments. Has limited load testing and no independent "
                  "production release ownership.",
        "priority": ["Python and FastAPI REST", "PostgreSQL", "Redis", "Authentication", "Automated testing",
                     "Docker and release gaps", "Scalability gap"],
        "facts": ["Two years of experience", "Redis was an expiring cache and did not own durable tickets",
                  "Corrected test count from 12 to 7", "No independent production release or load test"],
        "long": [
            "I built part of a ticketing API for a small customer support team. I wrote the FastAPI routes to open and update tickets. I used PostgreSQL as the durable store. I added a Redis cache for a dashboard query because the team checked the same summary throughout the day.",
            "The first version showed old values after a ticket closed. I set a short expiry and invalidated the summary after the database transaction committed. When Redis was unavailable, the endpoint read the summary from PostgreSQL. We accepted that it would be slower in that case.",
            "I wrote a few unit tests and helped the senior engineer deploy an image to staging. I haven't run a real load test or shipped a production release myself. I'd need guidance on both.",
        ],
        "replies": [
            ("fastapi|rest|python|endpoint|api", "I wrote create and update ticket routes. FastAPI validated the fields through Pydantic. Error responses used the same structure so the client could show a useful message."),
            ("postgres|database|sql|transaction|index|schema", "I stored tickets and their status history in PostgreSQL. An index on team and status helped for the dashboard. The database was our source of truth."),
            ("redis|cache|expire|invalida", "Redis cached the summary for a short time. We invalidated it after commit. We never stored the durable ticket in Redis."),
            ("auth|jwt|identity|session|token|permission|sign", "We decoded the token before checking its claims. At first I thought decoding verified the signature. I haven't designed the verification flow myself. What would you expect me to check?"),
            ("test|assert|regression|coverage|integration", "I remember writing twelve tests for the ticket handlers. They were mostly unit tests. I didn't cover multiple requests racing to update a ticket."),
            ("docker|deploy|release|production|staging|container", "I used Docker for local development and helped with staging. In production, uh, the image, I mean we had the staging image. I haven't personally done a production deployment."),
            ("load|scal|concurr|traffic|async|throughput", "I've never run a real load test. I know I would start by measuring traffic and database connection usage. I don't know how to size the pool yet."),
            ("log|error|monitor|reliab|fail", "I logged request IDs and the route name. When Redis failed the endpoint fell back to PostgreSQL. I didn't set up automated alerting."),
            ("unknown|new|concept|approach|learn", "I haven't used that term in practice. Could you explain briefly what it means in the context of the service?"),
            ("trade.off|lesson|challenge|improv|decision", "I would add an integration test for cache invalidation and document the fallback. I found the stale dashboard difficult to reproduce at first."),
            ("team|contribut|own|role|responsib", "I owned the ticket routes and a few tests. My senior colleague reviewed the schema and managed production. I helped prepare the staging image."),
        ],
        "correction": "I checked my notes. I said twelve tests earlier. I wrote seven of those tests. The rest were written by my colleague.",
        "correction_after": "topic-5",
        "candidate_question": "Does the job description say who supports a new developer during production releases?",
    },
)

GENERAL = (
    ("repeat", "Sorry, could you repeat the question?"),
    ("clarify", "Could you be a bit more specific about the example you'd like?"),
    ("pause", "Hmm, let me think for a second. Could you give me a specific example?"),
    ("interrupt", "Sorry to interrupt. Could we take that one question at a time?"),
    ("redirect", "Before we continue, could I ask about the role?"),
    ("redirect-again", "Sorry, I meant what is listed in the job description."),
    ("unknown", "I haven't worked with that directly. Could you explain what aspect you'd like me to discuss?"),
    ("candidate-close", "Thanks. You've answered my questions about the role."),
)


def cases() -> list[dict]:
    result = []
    for profile in PROFILES:
        turns = [{"label": phase, "gate": phase, "text": text} for phase, text in GATES]
        turns.append({"label": "project", "match": r"project|experience|recent|background|built|work",
                      "text": " ".join(profile["long"]), "segments": profile["long"], "pause_ms": 550,
                      "long_answer": True})
        turns.extend({"label": f"topic-{i + 1}", "match": match, "text": text,
                      "noise": profile["id"] == "sana-backend" and i in (2, 6)}
                     for i, (match, text) in enumerate(profile["replies"]))
        turns.extend({"label": label, "text": text} for label, text in GENERAL)
        turns.extend({"label": label, "text": profile[field]} for label, field in
                     (("correction", "correction"), ("job-question", "candidate_question")))
        result.append({
            "id": profile["id"], "focus": f'{profile["role"]}, {profile["experience_years"]} years',
            "language": "en", "recognition_profile": "indian_english", "network": profile["network"],
            "limit_seconds": 630, "target_duration_seconds": 600, "recording_mode": "verbal_consent",
            "adaptive_interview": True, "priority_jd": profile["priority"], "reference_facts": profile["facts"],
            "correction_after": profile["correction_after"],
            "role_topics": profile["priority"], "interruptions": profile["id"] == "sana-backend",
            "interview": {"role": profile["role"], "candidate_name": profile["candidate_name"],
                          "job_description": profile["jd"], "resume_text": profile["resume"],
                          "priority_requirements": profile["priority"],
                          "target_duration_seconds": 600},
            "turns": turns,
        })
    return result
