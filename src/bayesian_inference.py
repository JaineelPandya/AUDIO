"""
Hierarchical Bayesian + Event-Based Inference
for Telecom Call Outcome Classification
"""

# --------------------------------------------------
# FINAL OUTPUT CLASSES
# --------------------------------------------------
FINAL_CLASSES = [
    "call picked",
    "BUSY",
    "SWITCHED OFF",
    "Incoming Unavailable",
    "Network Error",
    "Ringing",
    "call dropped off",
    "ERROR",
]

# --------------------------------------------------
# LEVEL 1: Acoustic states
# --------------------------------------------------
Y1 = ["SPEECH", "IVR_TONE", "SILENCE"]

# --------------------------------------------------
# LEVEL 2: Interaction outcome P(y2 | y1)
# --------------------------------------------------
P_y2_given_y1 = {
    "SPEECH": {
        "HUMAN_ANSWERED": 0.85,
        "NO_ANSWER": 0.10,
        "INTERRUPTED": 0.05,
    },
    "IVR_TONE": {
        "HUMAN_ANSWERED": 0.02,
        "NO_ANSWER": 0.90,  # IVR tone strongly indicates no answer
        "INTERRUPTED": 0.08,
    },
    "SILENCE": {
        "HUMAN_ANSWERED": 0.02,
        "NO_ANSWER": 0.80,
        "INTERRUPTED": 0.18,
    },
}

# --------------------------------------------------
# LEVEL 3: Telecom reason P(y3 | y2)
# --------------------------------------------------
P_y3_given_y2 = {
    "HUMAN_ANSWERED": {
        "CALL_PICKED": 0.95,
        "UNKNOWN": 0.05,
    },
    "NO_ANSWER": {
        "BUSY": 0.40,  # Busy is the most common NO_ANSWER reason
        "SWITCHED_OFF": 0.25,
        "NETWORK_ERROR": 0.20,
        "INCOMING_UNAVAILABLE": 0.15,
    },
    "INTERRUPTED": {
        "CALL_DROPPED": 0.50,  # More likely for interruptions
        "NETWORK_ERROR": 0.35,
        "RINGING": 0.15,
    },
}

# --------------------------------------------------
# EVENT → ACOUSTIC STATE (y1)
# --------------------------------------------------
def infer_y1_from_events(events):
    """
    Convert detected EVENTS to P(y1 | x)
    
    Mapping strategy:
    - BUSY_TONE alone → NO_ANSWER (BUSY line) 
    - RINGING_TONE → SPEECH expected or Ringing outcome
    - CALL_DROPPED_EVENT → Disconnection (INTERRUPTED)
    - Mix of BUSY + CALL_DROPPED → Likely a BUSY line that dropped
    """
    if not events:
        # No distinctive events - balanced uncertainty
        return {"SPEECH": 0.33, "IVR_TONE": 0.33, "SILENCE": 0.34}

    busy_count = events.count("BUSY_TONE")
    ringing_count = events.count("RINGING_TONE")
    dropped_count = events.count("CALL_DROPPED_EVENT")
    speech_count = events.count("SPEECH")

    # Prioritize by count
    if speech_count > 0 and speech_count > (busy_count + dropped_count):
        # More speech events than tone events
        return {"SPEECH": 0.85, "IVR_TONE": 0.10, "SILENCE": 0.05}
    
    if ringing_count > 0:
        return {"SPEECH": 0.20, "IVR_TONE": 0.70, "SILENCE": 0.10}
    
    if dropped_count > busy_count:
        # More call dropped events - definitely interrupted
        return {"SPEECH": 0.10, "IVR_TONE": 0.20, "SILENCE": 0.70}
    
    if busy_count > 0:
        # Busy tone detected (with or without dropped)
        # This is likely an IVR tone (no answer case)
        return {"SPEECH": 0.05, "IVR_TONE": 0.80, "SILENCE": 0.15}

    # Fallback
    return {"SPEECH": 0.33, "IVR_TONE": 0.33, "SILENCE": 0.34}

# --------------------------------------------------
# BAYESIAN INFERENCE: P(y3 | x)
# --------------------------------------------------
def infer_y3(P_y1):
    """
    P(y3|x) = sum_y2 sum_y1 P(y3|y2) P(y2|y1) P(y1|x)
    """
    P_y3 = {}

    for y1, p1 in P_y1.items():
        for y2, p2 in P_y2_given_y1.get(y1, {}).items():
            for y3, p3 in P_y3_given_y2.get(y2, {}).items():
                P_y3[y3] = P_y3.get(y3, 0.0) + p1 * p2 * p3

    return P_y3

# --------------------------------------------------
# FINAL EVENT-BASED DECISION (USED BY main.py)
# --------------------------------------------------
def infer_final_class_from_events(events, threshold=0.15):
    """
    FINAL decision function used by main.py
    Threshold reduced to 0.15 to avoid rejecting valid predictions.
    Only classes with very low confidence are marked UNKNOWN.
    """

    # 1️⃣ Bayesian reasoning
    P_y1 = infer_y1_from_events(events)
    P_y3 = infer_y3(P_y1)

    if not P_y3:
        return "Incoming Unavailable", 0.0

    # 2️⃣ Pick best telecom reason
    y3_label, confidence = max(P_y3.items(), key=lambda x: x[1])

    # 3️⃣ Map to FINAL_CLASSES
    y3_to_output = {
        "CALL_PICKED": "call picked",
        "BUSY": "BUSY",
        "SWITCHED_OFF": "SWITCHED OFF",
        "INCOMING_UNAVAILABLE": "Incoming Unavailable",
        "NETWORK_ERROR": "Network Error",
        "RINGING": "Ringing",
        "CALL_DROPPED": "call dropped off",
    }

    output_label = y3_to_output.get(y3_label, "Network Error")

    if confidence < threshold:
        return "UNKNOWN", confidence

    return output_label, confidence
