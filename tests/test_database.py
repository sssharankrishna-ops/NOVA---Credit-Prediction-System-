from src.database import Base, PredictionHistory, engine


def test_database_metadata_defines_prediction_history() -> None:
    Base.metadata.create_all(engine)
    assert "prediction_history" in Base.metadata.tables
    assert PredictionHistory.__table__.name == "prediction_history"
