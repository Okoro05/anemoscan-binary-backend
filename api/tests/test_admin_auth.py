from conftest import payload


def _create_capture(client):
    response = client.post("/api/captures", json=payload())
    assert response.status_code == 201, response.text
    return response.json()


def _login_admin(client, monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "admin_username", "test-admin")
    monkeypatch.setattr(settings, "admin_password", "test-password")
    response = client.post(
        "/api/admin/login",
        json={"username": "test-admin", "password": "test-password"},
    )
    assert response.status_code == 200, response.text
    return response


def test_admin_delete_requires_session_bound_csrf_header(client, monkeypatch):
    capture = _create_capture(client)
    _login_admin(client, monkeypatch)

    # The token is delivered in an authenticated response header, so a
    # frontend on a different host does not need to read the API host's cookie.
    me = client.get("/api/admin/me")
    assert me.status_code == 200
    csrf_token = me.headers.get("x-csrf-token")
    assert csrf_token

    rejected = client.delete(f"/api/admin/captures/{capture['id']}")
    assert rejected.status_code == 403
    assert rejected.json()["detail"] == "CSRF validation failed."

    deleted = client.delete(
        f"/api/admin/captures/{capture['id']}",
        headers={"X-CSRF-Token": csrf_token},
    )
    assert deleted.status_code == 204
    assert client.get("/api/admin/stats").json()["totalScans"] == 0


def test_admin_csrf_token_is_not_valid_without_admin_session(client, monkeypatch):
    _login_admin(client, monkeypatch)
    csrf_token = client.get("/api/admin/me").headers["x-csrf-token"]

    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as fresh_client:
        response = fresh_client.delete(
            "/api/admin/captures/1",
            headers={"X-CSRF-Token": csrf_token},
        )
        assert response.status_code == 401
