from types import SimpleNamespace
from unittest.mock import patch

from api.services.model_loader import load_champion_model


def test_load_champion_model():
    fake_model = object()
    mock_version = SimpleNamespace(version="7")

    with (
        patch("api.services.model_loader.set_tracking_uri") as mock_uri,
        patch("api.services.model_loader.MlflowClient") as mock_client_class,
        patch(
            "api.services.model_loader.load_model",
            return_value=fake_model,
        ) as mock_load_model,
    ):
        mock_client = mock_client_class.return_value

        mock_client.get_model_version_by_alias.return_value = mock_version

        model, version = load_champion_model()

        assert model is fake_model
        assert version == "7"

        mock_uri.assert_called_once()
        mock_client.get_model_version_by_alias.assert_called_once_with(
            "Banking-Customer-Churn", "champion"
        )
        mock_load_model.assert_called_once_with(
            "models:/Banking-Customer-Churn@champion"
        )
