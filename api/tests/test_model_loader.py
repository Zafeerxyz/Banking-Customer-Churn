from api.services.model_loader import load_champion_model


def test_load_champion_model():
    model, version = load_champion_model()

    assert model is not None
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")
    assert version is not None
