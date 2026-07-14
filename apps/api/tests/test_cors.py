from fastapi.testclient import TestClient

from kayak_api.main import app


def test_upload_preflight_allows_vite_loopback_origin() -> None:
    with TestClient(app) as client:
        for origin in ("http://127.0.0.1:5173", "http://127.0.0.1:5176"):
            response = client.options(
                "/api/v1/analyses/an_test/upload?token=test-token",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "PUT",
                    "Access-Control-Request-Headers": "content-type",
                },
            )

            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == origin
            assert "PUT" in response.headers["access-control-allow-methods"]
