import os
import json
import pytest
from pathlib import Path
from llm_debugger.checks import run_token_waste_check, calculate_semantic_drift

def test_token_waste_heuristic():
    prompt = "This is a really long prompt with lots of words " * 200
    is_waste, msg = run_token_waste_check(prompt, 1800, 10)
    assert is_waste == True
    assert "repetitive" in msg

    prompt2 = "Short diverse text prompt " + " ".join(str(i) for i in range(2000))
    is_waste2, msg2 = run_token_waste_check(prompt2, 2100, 10)
    assert is_waste2 == True
    assert "Massive context" in msg2

    prompt_good = "Short prompt asking a question." + " ".join(str(i) for i in range(200))
    is_waste3, msg3 = run_token_waste_check(prompt_good, 150, 50)
    assert is_waste3 == False

def test_semantic_drift(tmp_path):
    baseline_dir = tmp_path / ".llm_traces" / "baselines"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    baseline_name = "test_base"
    
    base_file = baseline_dir / f"{baseline_name}.json"
    dataset = [
        {
            "prompt": "What is the capital of France",
            "response": "The capital of France is Paris"
        }
    ]
    with open(base_file, "w") as f:
        json.dump(dataset, f)
        
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        score, alert = calculate_semantic_drift(
            "What is the capital of France",
            "Paris is the capital of France",
            baseline_name,
            0.5
        )
        assert score is not None
        assert alert == False, f"Score {score} should not trigger alert threshold 0.5"
        
        score2, alert2 = calculate_semantic_drift(
            "What is the capital of France",
            "I don't know",
            baseline_name,
            0.5
        )
        assert alert2 == True, f"Score {score2} should trigger alert threshold 0.5"
    finally:
        os.chdir(old_cwd)
