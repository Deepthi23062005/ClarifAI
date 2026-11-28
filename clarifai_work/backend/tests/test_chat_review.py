import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app import main
from app.database import Base, get_db
from app.models import DirectMessage, PendingChatMessage, PendingDirectMessage, User
from app.security import create_token


@pytest.fixture
def api_client(monkeypatch):
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    test_sessions = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def override_get_db():
        db = test_sessions()
        try:
            yield db
        finally:
            db.close()

    async def no_op(*_args, **_kwargs):
        return None

    main.app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(main.chat_hub, "startup", no_op)
    monkeypatch.setattr(main.chat_hub, "shutdown", no_op)
    monkeypatch.setattr(main.chat_hub, "broadcast", no_op)
    with TestClient(main.app) as client:
        yield client, test_sessions
    main.app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


def create_user(test_sessions, name, email):
    with test_sessions() as db:
        user = User(name=name, email=email, password_hash="test-only")
        db.add(user)
        db.commit()
        db.refresh(user)
        return user.id, create_token(user.id)


def auth(token):
    return {"Authorization": f"Bearer {token}"}


def clear_analysis_result():
    return {
        "is_ambiguous": False,
        "needs_clarification": False,
        "resolved_interpretation": None,
        "ambiguity_count": 0,
        "overall_explanation": "No significant ambiguity detected.",
        "ambiguities": [],
        "clarification_question": None,
        "provider": "test",
        "analysis_status": "success",
        "confidence_notice": "Confidence is an estimate.",
    }


def test_normal_chat_requires_confirmation_and_scopes_tokens(api_client, monkeypatch):
    client, test_sessions = api_client
    _, owner_token = create_user(test_sessions, "Owner", "owner@example.test")
    _, other_token = create_user(test_sessions, "Other", "other@example.test")
    assert client.get("/api/documents", headers=auth(owner_token)).status_code == 200

    async def clear_analysis(*_args, **_kwargs):
        return clear_analysis_result()

    monkeypatch.setattr(main, "analyze_meaning", clear_analysis)
    chat = client.post(
        "/api/chats", json={"title": "New conversation"}, headers=auth(owner_token)
    ).json()
    chat_id = chat["id"]
    assert client.post(
        f"/api/chats/{chat_id}/messages",
        json={"content": "Direct send"},
        headers=auth(owner_token),
    ).status_code == 403

    review_response = client.post(
        f"/api/chats/{chat_id}/analyze",
        json={"content": "I ate an apple."},
        headers=auth(owner_token),
    )
    assert review_response.status_code == 200
    review_token = review_response.json()["review_token"]
    assert client.get(
        f"/api/chats/{chat_id}/messages", headers=auth(owner_token)
    ).json() == []

    confirmed = client.post(
        f"/api/chats/{chat_id}/confirm",
        json={"confirmation_token": review_token, "content": "I ate an apple."},
        headers=auth(owner_token),
    )
    assert confirmed.status_code == 200
    with test_sessions() as db:
        pending = db.query(PendingChatMessage).filter_by(token=review_token).one()
        assert pending.original_content == ""
        assert pending.used
    assert len(client.get(
        f"/api/chats/{chat_id}/messages", headers=auth(owner_token)
    ).json()) == 1
    replay = client.post(
        f"/api/chats/{chat_id}/confirm",
        json={"confirmation_token": review_token, "content": "Send again"},
        headers=auth(owner_token),
    )
    assert replay.status_code == 400
    cancelled_review = client.post(
        f"/api/chats/{chat_id}/analyze",
        json={"content": "Another draft"},
        headers=auth(owner_token),
    ).json()
    cancel_token = cancelled_review["review_token"]
    assert client.post(
        f"/api/chats/{chat_id}/cancel",
        json={"review_token": cancel_token},
        headers=auth(owner_token),
    ).status_code == 200
    assert client.post(
        f"/api/chats/{chat_id}/confirm",
        json={"confirmation_token": cancel_token, "content": "Should not send"},
        headers=auth(owner_token),
    ).status_code == 400
    assert client.post(
        f"/api/chats/{chat_id}/analyze",
        json={"content": "I ate an apple."},
        headers=auth(other_token),
    ).status_code == 404


def test_private_chat_external_context_is_sender_scoped_and_confirmation_is_required(
    api_client, monkeypatch
):
    client, test_sessions = api_client
    owner_id, owner_token = create_user(test_sessions, "Owner", "owner2@example.test")
    recipient_id, recipient_token = create_user(
        test_sessions, "Recipient", "recipient@example.test"
    )
    outsider_id, outsider_token = create_user(
        test_sessions, "Outsider", "outsider@example.test"
    )
    chat = client.post(
        "/api/direct-chats",
        json={"target_user_id": recipient_id},
        headers=auth(owner_token),
    ).json()
    chat_id = chat["id"]
    with test_sessions() as db:
        db.add_all([
            DirectMessage(
                conversation_id=chat_id,
                sender_id=owner_id,
                content="Owner's prior message",
            ),
            DirectMessage(
                conversation_id=chat_id,
                sender_id=recipient_id,
                content="Recipient's private message",
            ),
        ])
        db.commit()

    observed = {}

    async def clear_analysis(text, conversation_context=None, allow_external_provider=False):
        observed.update(
            text=text,
            context=conversation_context,
            external=allow_external_provider,
        )
        return clear_analysis_result()

    monkeypatch.setattr(main, "analyze_meaning", clear_analysis)
    analysis = client.post(
        f"/api/direct-chats/{chat_id}/analysis",
        json={
            "content": "I ate an apple.",
            "allow_external_provider": True,
            "use_conversation_context": True,
        },
        headers=auth(owner_token),
    )
    assert analysis.status_code == 200
    assert observed["context"] == ["Owner's prior message"]
    assert observed["external"] is True
    assert client.post(
        f"/api/direct-chats/{chat_id}/messages",
        json={"content": "Bypass review"},
        headers=auth(owner_token),
    ).status_code == 403
    assert client.get(
        f"/api/direct-chats/{chat_id}/messages", headers=auth(outsider_token)
    ).status_code == 404

    review = client.post(
        f"/api/direct-chats/{chat_id}/analyze",
        json={"content": "I ate an apple."},
        headers=auth(owner_token),
    ).json()
    token = review["confirmation_token"]
    unauthorized = client.post(
        f"/api/direct-chats/{chat_id}/confirm",
        json={"confirmation_token": token, "content": "Wrong user"},
        headers=auth(recipient_token),
    )
    assert unauthorized.status_code == 400
    assert len(client.get(
        f"/api/direct-chats/{chat_id}/messages", headers=auth(owner_token)
    ).json()) == 2
    confirmed = client.post(
        f"/api/direct-chats/{chat_id}/confirm",
        json={"confirmation_token": token, "content": "I ate an apple."},
        headers=auth(owner_token),
    )
    assert confirmed.status_code == 200
    with test_sessions() as db:
        pending = db.query(PendingDirectMessage).filter_by(token=token).one()
        assert pending.original_content == ""
        assert pending.approved_content == ""
        assert pending.used
    assert len(client.get(
        f"/api/direct-chats/{chat_id}/messages", headers=auth(owner_token)
    ).json()) == 3
