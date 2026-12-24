from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Barrier

import pytest
from fastapi.testclient import TestClient

from app.agent_profiles import agent_profile
from app.main import create_app
from app.services.mira_appointments import PROPOSAL_SECONDS, MiraError, SqliteMiraRepository
from app.services.mira_conversation import MiraConversation, ProposalRef, TOOL_CONTRACTS
from app.services.mira_dataset import KOLKATA
from app.voice.interview import INTERVIEWER_NAME, InterviewState, SANA_SYSTEM_PROMPT
from conftest import make_settings

TOKEN = "only-a-test-operator-secret-for-mira-simulation"
BASE = "/api/mira/simulation"


@pytest.fixture
def clock():
    current = [datetime(2030, 1, 7, 8, tzinfo=KOLKATA).timestamp()]
    return current


@pytest.fixture
def repo(tmp_path: Path, clock):
    return SqliteMiraRepository(tmp_path / "mira" / "mira.sqlite3", lambda: clock[0])


@pytest.fixture
def client(repo, tmp_path, provider):
    settings = make_settings(
        conversation_operator_token=TOKEN, conversation_session_db=str(tmp_path / "operators.sqlite3"),
        live_calls_enabled=False,
    )
    app = create_app(settings, provider.transport())
    app.state.mira_repository = repo
    return TestClient(
        app, base_url="http://localhost", client=("127.0.0.1", 12345),
        headers={"Authorization": "Bearer " + TOKEN},
    )


def verified(repo, patient="P030", owner="operator"):
    session = repo.start(owner)
    repo.initiate_verification(owner, session, patient)
    assert repo.verify(owner, session, repo.inbox(owner, session)["code"])
    return session


def prepare(repo, session, operation="book", slot=None, appointment=None, owner="operator"):
    return repo.prepare(owner, session, operation, slot_id=slot, appointment_id=appointment)


def ref(proposal):
    return ProposalRef(proposal_id=proposal["id"], generation=proposal["generation"])


def acknowledge(repo, session, proposal, owner="operator"):
    repo.acknowledge(owner, session, **ref(proposal).model_dump())


def commit(repo, session, proposal, owner="operator"):
    acknowledge(repo, session, proposal, owner)
    return MiraConversation(repo).respond(owner, session, "Yes, please", ref(proposal))["result"]


def test_agent_profiles_are_independent_and_arjun_retains_existing_configuration(client):
    settings = make_settings(sana_tts_english_model="flux-rohan-en")
    arjun = agent_profile("arjun", settings)
    mira = agent_profile("mira", settings)
    assert arjun.name == INTERVIEWER_NAME == "Arjun"
    assert arjun.system_prompt == SANA_SYSTEM_PROMPT and arjun.state_type is InterviewState
    assert arjun.tts_voice == "flux-rohan-en" and mira.tts_voice == "flux-deepak-en"
    assert arjun.tools == () and "prepare_booking" in mira.tools
    assert arjun.state_type is not mira.state_type and arjun.recording_policy != mira.recording_policy
    assert arjun.authorization_policy != mira.authorization_policy
    assert TOOL_CONTRACTS["confirm_booking"].authority == "trusted_simulator"
    assert "code" not in TOOL_CONTRACTS["verify_patient"].arguments.model_json_schema()["properties"]
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/conversations/config").status_code == 200
    assert client.post(BASE + "/sessions", json={"agent_id": "arjun"}).json()["agent_id"] == "mira"


def test_directory_catalog_and_current_slots(repo):
    assert len(repo.catalog()["departments"]) == 8
    assert len(repo.catalog()["specializations"]) == 15
    assert len(repo.directory()) == 15 and len(repo.demo_patients()) == 30
    assert repo.directory("ananya")[0]["specialization"] == "Preventive Cardiology"
    assert repo.directory("movement disorders")[0]["department_id"] == "neurology"
    assert len(repo.directory(department="orthopaedics")) == 2
    assert repo.doctor("D01")["working_hours"][0]["opens"] == "10:00"
    times = repo.slots("D01")
    assert times[0]["starts_at"].endswith("+05:30")
    assert times[-1]["starts_at"][:10] <= "2030-02-05"
    assert not repo.slots("D01", "2030-01-10")  # seeded leave
    assert len(repo.slots("D01", "2030-01-14")) == 4  # blocked staff meeting


def test_simulated_verification_is_scoped_rate_limited_and_codes_are_separate(repo, clock):
    session = repo.start("operator")
    with pytest.raises(MiraError, match="Verify"):
        repo.appointments("operator", session)
    repo.initiate_verification("operator", session, "P001")
    code = repo.inbox("operator", session)["code"]
    assert code not in str(repo.snapshot("operator", session))
    with pytest.raises(MiraError, match="unavailable"):
        repo.inbox("another-operator", session)
    other_code = "111111" if code != "111111" else "222222"
    for _ in range(5):
        assert not repo.verify("operator", session, other_code)
    assert not repo.verify("operator", session, code)
    assert repo.inbox("operator", session) is None
    with pytest.raises(MiraError, match="Wait"):
        repo.initiate_verification("operator", session, "P001")
    clock[0] += 301
    repo.initiate_verification("operator", session, "P001")
    assert repo.verify("operator", session, repo.inbox("operator", session)["code"])
    assert repo.inbox("operator", session) is None
    with pytest.raises(MiraError, match="switch patients"):
        repo.initiate_verification("operator", session, "P002")


def test_code_expiry_does_not_verify(repo, clock):
    session = repo.start("operator")
    repo.initiate_verification("operator", session, "P030")
    code = repo.inbox("operator", session)["code"]
    clock[0] += 300
    assert not repo.verify("operator", session, code)


def test_local_auth_origin_and_cross_patient_boundaries(client, repo):
    with TestClient(client.app, base_url="http://localhost", client=("127.0.0.1", 12345)) as guest:
        assert guest.get(BASE + "/doctors").status_code == 401
    with TestClient(client.app, base_url="http://localhost", client=("192.0.2.9", 12345),
                    headers=client.headers) as remote:
        assert remote.get(BASE + "/doctors").status_code == 404
    assert client.get(BASE + "/doctors", headers={"Host": "hospital.example"}).status_code == 404
    browser = TestClient(client.app, base_url="https://localhost", client=("127.0.0.1", 12345))
    assert browser.post("/api/operator/session", headers={
        "Origin": "http://localhost:5173", "X-AiraLexo-Request": "dashboard", "Authorization": "Bearer " + TOKEN,
    }).status_code == 200
    assert browser.post(BASE + "/sessions").status_code == 403
    assert browser.post(BASE + "/sessions", headers={
        "Origin": "http://localhost:5173", "X-AiraLexo-Request": "dashboard",
    }).status_code == 201
    session = verified(repo, "P030")
    other = verified(repo, "P001")
    appointment = repo.appointments("operator", other)[0]
    assert repo.appointments("operator", session) == []
    with pytest.raises(MiraError, match="No matching appointment"):
        prepare(repo, session, "cancel", appointment=appointment["id"])


def test_verified_api_booking_flow_result_history_and_idempotency(client, provider):
    session = client.post(BASE + "/sessions").json()
    path = BASE + "/sessions/" + session["id"]
    slot = client.get(BASE + "/slots", params={"doctor_id": "D01"}).json()[0]
    assert "Mira Demo Hospital" in session["greeting"]
    assert client.get(path + "/appointments").status_code == 403
    assert client.post(path + "/proposals", json={"operation": "book", "slot_id": slot["id"]}).status_code == 403
    assert client.post(path + "/verification", json={"patient_id": "P030"}).status_code == 202
    inbox = client.get(path + "/inbox")
    assert inbox.headers["cache-control"] == "private, no-store"
    assert client.post(path + "/verification/verify", json={"code": inbox.json()["code"]}).json()["verified"]
    proposal = client.post(path + "/proposals", json={"operation": "book", "slot_id": slot["id"]}).json()
    answer = {"text": "Yes, go ahead", "proposal": ref(proposal).model_dump()}
    assert client.post(path + "/messages", json={**answer, "role": "assistant"}).status_code == 422
    assert client.post(path + "/messages", json=answer).json()["detail"]["code"] == "readback_not_acknowledged"
    assert client.get(path + "/appointments").json() == []
    assert client.post(path + f"/proposals/{proposal['id']}/readback",
                       params={"generation": proposal["generation"]}).status_code == 204
    first = client.post(path + "/messages", json=answer)
    assert first.status_code == 200
    assert first.json()["result"]["appointment"]["slot_id"] == slot["id"]
    assert client.post(path + "/messages", json=answer).json() == first.json()
    assert len(client.get(path + "/history").json()) == 1
    assert slot["id"] not in {row["id"] for row in client.get(BASE + "/slots?doctor_id=D01").json()}
    assert provider.requests == []


def test_two_simultaneous_bookings_cannot_claim_same_slot(repo):
    sessions = [verified(repo, patient) for patient in ("P029", "P030")]
    slot = repo.slots("D01")[0]["id"]
    proposals = [prepare(repo, session, slot=slot) for session in sessions]
    barrier = Barrier(2)

    def try_booking(pair):
        barrier.wait(timeout=5)
        try:
            return commit(repo, *pair)["outcome"]
        except MiraError as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(try_booking, zip(sessions, proposals, strict=True)))
    assert sorted(results) == ["committed", "slot_unavailable"]
    assert sum(len(repo.history("operator", session)) for session in sessions) == 1


def test_simultaneous_retries_return_one_committed_result(repo):
    session = verified(repo)
    proposal = prepare(repo, session, slot=repo.slots("D01")[0]["id"])
    acknowledge(repo, session, proposal)
    barrier = Barrier(2)

    def confirm():
        barrier.wait(timeout=5)
        return MiraConversation(repo).respond("operator", session, "Yes", ref(proposal))["result"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(confirm)
        second = executor.submit(confirm)
        assert first.result() == second.result()
    assert len(repo.appointments("operator", session)) == len(repo.history("operator", session)) == 1


def test_existing_confirmation_reschedule_cancel_and_history(repo):
    session = verified(repo)
    first, second = repo.slots("D01")[:2]
    appointment = commit(repo, session, prepare(repo, session, slot=first["id"]))["appointment"]
    appointment_id = appointment["id"]
    confirm = prepare(repo, session, "confirm_existing", appointment=appointment_id)
    assert commit(repo, session, confirm)["appointment"]["status"] == "confirmed"
    change = prepare(repo, session, "reschedule", second["id"], appointment_id)
    assert "move your appointment from" in change["readback"]
    moved = commit(repo, session, change)["appointment"]
    assert moved["id"] == appointment_id and moved["slot_id"] == second["id"]
    assert moved["version"] == 3 and moved["status"] == "booked"
    cancelled = commit(repo, session, prepare(repo, session, "cancel", appointment=appointment_id))["appointment"]
    assert cancelled["status"] == "cancelled"
    assert {first["id"], second["id"]} <= {row["id"] for row in repo.slots("D01")}
    assert [event["operation"] for event in repo.history("operator", session)] == [
        "cancel", "reschedule", "confirm_existing", "book",
    ]


def test_failed_reschedule_preserves_original_appointment_and_history(repo):
    session = verified(repo)
    competitor = verified(repo, "P029")
    first, second = repo.slots("D01")[:2]
    original = commit(repo, session, prepare(repo, session, slot=first["id"]))["appointment"]
    change = prepare(repo, session, "reschedule", second["id"], original["id"])
    commit(repo, competitor, prepare(repo, competitor, slot=second["id"]))
    with pytest.raises(MiraError, match="unavailable"):
        commit(repo, session, change)
    assert repo.appointments("operator", session) == [original]
    assert len(repo.history("operator", session)) == 1


def test_old_version_conflict_between_sessions_for_same_patient(repo):
    first = verified(repo)
    second = verified(repo)
    open_slots = repo.slots("D01")
    appointment = commit(repo, first, prepare(repo, first, slot=open_slots[0]["id"]))["appointment"]
    stale = prepare(repo, first, "cancel", appointment=appointment["id"])
    change = prepare(repo, second, "reschedule", open_slots[1]["id"], appointment["id"])
    commit(repo, second, change)
    with pytest.raises(MiraError, match="appointment changed"):
        commit(repo, first, stale)


def test_expired_replaced_and_cross_session_proposals_are_rejected(repo, clock):
    session = verified(repo)
    other = verified(repo)
    slot = repo.slots("D01")[0]["id"]
    older = prepare(repo, session, slot=slot)
    acknowledge(repo, session, older)
    current = prepare(repo, session, slot=slot)
    assert current["generation"] > older["generation"]
    with pytest.raises(MiraError, match="expired or was replaced"):
        acknowledge(repo, session, older)
    with pytest.raises(MiraError, match="does not match"):
        acknowledge(repo, other, current)
    acknowledge(repo, session, current)
    clock[0] += PROPOSAL_SECONDS
    with pytest.raises(MiraError, match="expired"):
        MiraConversation(repo).respond("operator", session, "Yes", ref(current))
    assert not repo.appointments("operator", session)


@pytest.mark.parametrize("response", ["Yes, but Tuesday", "Sure, unless it is the morning", "No, please don't",
                                      "Yes, actually change the time", "Okay?"])
def test_conflicting_or_ambiguous_response_cannot_authorize_appointment(repo, response):
    session = verified(repo)
    current = prepare(repo, session, slot=repo.slots("D01")[0]["id"])
    acknowledge(repo, session, current)
    conversation = MiraConversation(repo)
    assert conversation.respond("operator", session, response, ref(current))["intent"] in {
        "declined_or_changed", "clarification",
    }
    with pytest.raises(MiraError):
        conversation.respond("operator", session, "Yes", ref(current))
    assert not repo.appointments("operator", session)


def test_handoff_clears_proposal_and_remains_simulated(client, repo):
    session = client.post(BASE + "/sessions").json()
    path = BASE + "/sessions/" + session["id"]
    assert client.post(path + "/messages", json={"text": "I want a diagnosis"}).json()["outcome"] == "simulated_not_transferred"
    emergency = client.post(path + "/messages", json={"text": "123456. I need an ambulance."}).json()
    assert emergency["intent"] == "emergency" and "112" in emergency["reply"]
    other = verified(repo)
    pending = prepare(repo, other, slot=repo.slots("D01")[0]["id"])
    acknowledge(repo, other, pending)
    assert MiraConversation(repo).handoff("operator", other, "caller_requested")["outcome"] == "simulated_not_transferred"
    assert repo.snapshot("operator", other)["pending"] is None


def test_reset_rejects_active_sessions_and_restores_fixtures(client, repo):
    initial = repo.demo_patients()
    session = client.post(BASE + "/sessions").json()
    assert client.post(BASE + "/reset").json()["detail"]["code"] == "active_simulations"
    assert client.delete(BASE + "/sessions/" + session["id"]).status_code == 204
    assert client.post(BASE + "/reset").status_code == 204
    assert repo.demo_patients() == initial
    assert client.get(BASE + "/sessions/" + session["id"]).status_code == 404


def test_text_directory_and_appointment_disclosure(client):
    session = client.post(BASE + "/sessions").json()
    path = BASE + "/sessions/" + session["id"] + "/messages"
    response = client.post(path, json={"text": "Do you have someone in general medicine?"}).json()
    assert response["intent"] == "directory" and len(response["doctors"]) == 2
    assert client.post(path, json={"text": "When is Ananya Deshmukh available?"}).json()["slots"]
    response = client.post(path, json={"text": "Show my appointments"}).json()
    assert response["intent"] == "verification" and "appointments" not in response
