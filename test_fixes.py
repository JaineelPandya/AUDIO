#!/usr/bin/env python3
"""
Test script to verify all fixes
"""

from src.bayesian_inference import predict_label
import torch

print("=" * 60)
print("Testing Bayesian Inference Fixes")
print("=" * 60)

# Test 1: High confidence classifier prediction
print("\n[Test 1] High confidence CALL PICKED")
label, conf, _ = predict_label(
    audio_features=None,
    classifier_label="call picked",
    classifier_score=0.85,
    threshold=0.25
)
print(f"  → Label: {label} | Confidence: {conf:.3f}")
assert label == "call picked", f"Expected 'call picked', got '{label}'"
assert conf > 0.6, f"Expected confidence > 0.6, got {conf}"
print("  ✓ PASS")

# Test 2: Medium confidence BUSY
print("\n[Test 2] Medium confidence BUSY")
label, conf, _ = predict_label(
    audio_features=None,
    classifier_label="BUSY",
    classifier_score=0.55,
    threshold=0.25
)
print(f"  → Label: {label} | Confidence: {conf:.3f}")
assert label == "BUSY", f"Expected 'BUSY', got '{label}'"
assert 0.15 < conf < 0.4, f"Expected confidence in (0.15, 0.4), got {conf}"
print("  ✓ PASS")

# Test 3: Low confidence (should be UNKNOWN)
print("\n[Test 3] Low confidence → UNKNOWN")
label, conf, _ = predict_label(
    audio_features=None,
    classifier_label="wrong",
    classifier_score=0.15,
    threshold=0.25
)
print(f"  → Label: {label} | Confidence: {conf:.3f}")
assert label == "UNKNOWN", f"Expected 'UNKNOWN', got '{label}'"
print("  ✓ PASS")

# Test 4: Ringing classification
print("\n[Test 4] Ringing detection")
label, conf, _ = predict_label(
    audio_features=None,
    classifier_label="Ringing",
    classifier_score=0.60,
    threshold=0.25
)
print(f"  → Label: {label} | Confidence: {conf:.3f}")
assert label == "Ringing", f"Expected 'Ringing', got '{label}'"
print("  ✓ PASS")

# Test 5: Switched Off
print("\n[Test 5] Switched Off classification")
label, conf, _ = predict_label(
    audio_features=None,
    classifier_label="SWITCHED OFF",
    classifier_score=0.70,
    threshold=0.25
)
print(f"  → Label: {label} | Confidence: {conf:.3f}")
assert label == "SWITCHED OFF", f"Expected 'SWITCHED OFF', got '{label}'"
print("  ✓ PASS")

# Test 6: Call Dropped
print("\n[Test 6] Call Dropped classification")
label, conf, _ = predict_label(
    audio_features=None,
    classifier_label="call dropped off",
    classifier_score=0.65,
    threshold=0.25
)
print(f"  → Label: {label} | Confidence: {conf:.3f}")
assert label == "call dropped off", f"Expected 'call dropped off', got '{label}'"
print("  ✓ PASS")

# Test 7: Network Error
print("\n[Test 7] Network Error classification")
label, conf, _ = predict_label(
    audio_features=None,
    classifier_label="Network Error",
    classifier_score=0.52,
    threshold=0.25
)
print(f"  → Label: {label} | Confidence: {conf:.3f}")
assert label == "Network Error", f"Expected 'Network Error', got '{label}'"
print("  ✓ PASS")

# Test 8: None classifier label (should be UNKNOWN)
print("\n[Test 8] None classifier label → UNKNOWN")
label, conf, _ = predict_label(
    audio_features=None,
    classifier_label=None,
    classifier_score=0.0,
    threshold=0.25
)
print(f"  → Label: {label} | Confidence: {conf:.3f}")
assert label == "UNKNOWN", f"Expected 'UNKNOWN', got '{label}'"
print("  ✓ PASS")

print("\n" + "=" * 60)
print("Testing Matcher with Edge Cases")
print("=" * 60)

from src.matcher import AudioSubsetMatcher

matcher = AudioSubsetMatcher()

# Test 9: Empty embeddings
print("\n[Test 9] Empty embeddings → 0.0 score")
empty = torch.zeros((0, 128))
full = torch.randn((10, 128))
score = matcher.sliding_cosine_similarity(full, empty)
print(f"  → Score: {score}")
assert score == 0.0, f"Expected 0.0 for empty embedding, got {score}"
print("  ✓ PASS")

# Test 10: None embeddings
print("\n[Test 10] None embeddings → 0.0 score")
score = matcher.sliding_cosine_similarity(None, None)
print(f"  → Score: {score}")
assert score == 0.0, f"Expected 0.0 for None embeddings, got {score}"
print("  ✓ PASS")

# Test 11: Valid embeddings
print("\n[Test 11] Valid embeddings → reasonable score")
small = torch.randn((5, 128))
big = torch.randn((20, 128))
small = small / torch.norm(small, dim=1, keepdim=True)
big = big / torch.norm(big, dim=1, keepdim=True)
score = matcher.sliding_cosine_similarity(big, small)
print(f"  → Score: {score}")
assert -1.0 <= score <= 1.0, f"Expected score in [-1, 1], got {score}"
print("  ✓ PASS")

print("\n" + "=" * 60)
print("✓ ALL TESTS PASSED!")
print("=" * 60)
