import pytest
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_ui():
    response = client.get("/")
    assert response.status_code == 200
    assert "Calorie Burn" in response.text

def test_contract_validation_422():
    invalid_payload = {"Gender": 1, "Height": 170.0, "Weight": 70.0, "Duration": 999.0, "Heart_Rate": 120.0, "Age_Group": 2}
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422

def test_domain_logic_regression():
    p_a = {"Gender": 1, "Height": 175.0, "Weight": 80.0, "Duration": 20.0, "Heart_Rate": 120.0, "Age_Group": 2}
    p_b = p_a.copy()
    p_b["Duration"] = 50.0 # Higher duration
    
    res_a = client.post("/predict", json=p_a).json()["predicted_calories"]
    res_b = client.post("/predict", json=p_b).json()["predicted_calories"]
    assert res_b > res_a
