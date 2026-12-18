
import re

def analyze_text(text):
    text = text.upper()

    findings = []

    # 1. Check for explicit synthetic alteration markers
    alteration_markers = ["TESTMARK", "TEST MARK", "ALTERED"]

    for marker in alteration_markers:
        if marker in text:
            findings.append(f"Found alteration marker: {marker}")
    # 2. Display results
    print("\nTEXT ANALYSIS")
    print("----------------------------")

    if findings:
        for finding in findings:
            print("-", finding)
    else:
        print("No predefined text indicators found.")

    return findings
