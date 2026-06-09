"""Tests for the FastAPI API routes."""

import json
import os
import sys
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.api.main import app
from src.config import Settings, get_settings


@pytest.fixture
def override_settings(tmp_path):
    """Override settings for testing with a temp file database."""
    db_path = str(tmp_path / "test_experiments.db")
    test_settings = Settings(
        openrouter_api_key="test-key",
        database_path=db_path,
        experiment_timeout_seconds=5,
    )
    # Clear singleton cache for this test path so routes use the file-based DB
    from src.db.models import Database
    Database._instance_cache.pop(db_path, None)
    
    with patch("src.api.routes.get_settings", return_value=test_settings):
        with patch("src.api.main.get_settings", return_value=test_settings):
            yield test_settings


@pytest_asyncio.fixture
async def client(override_settings):
    """Fixture that provides an async test client."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


class TestAPIHealth:
    """Tests for the health endpoint."""

    @pytest.mark.asyncio
    async def test_health_check(self, client):
        """Test health check endpoint returns OK."""
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["version"] == "1.0.0"


class TestAPIExperiments:
    """Tests for experiment endpoints."""

    @pytest.mark.asyncio
    async def test_start_experiment_missing_data(self, client):
        """Test starting experiment with non-existent data file."""
        response = await client.post(
            "/experiment/start",
            params={
                "task_description": "Test task",
                "data_path": "/nonexistent/file.csv",
            },
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_get_nonexistent_experiment_status(self, client):
        """Test getting status for nonexistent experiment."""
        response = await client.get("/experiment/nonexistent-id/status")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_nonexistent_experiment_results(self, client):
        """Test getting results for nonexistent experiment."""
        response = await client.get("/experiment/nonexistent-id/results")
        assert response.status_code == 404


class TestAPIRoutes:
    """Tests for API route logic (without HTTP)."""

    @pytest.mark.asyncio
    async def test_start_experiment_validation(self):
        """Test that data_path is validated."""
        from src.api.routes import start_experiment
        from fastapi import HTTPException

        with patch("src.api.routes.load_dataset") as mock_load:
            mock_load.side_effect = FileNotFoundError("File not found")

            with pytest.raises(HTTPException) as exc_info:
                await start_experiment(
                    task_description="Test",
                    data_path="/nonexistent.csv",
                )
            assert exc_info.value.status_code == 400